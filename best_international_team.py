"""
International Squad Quality Index — Global Edition
====================================================
Ranks ALL ~210 FIFA member nations by the Elo ratings of the clubs
their players represent, weighted by current-season club appearances.

Data sources:
  - worldclubratings.com  (club Elo ratings, 2000+ clubs / 174 countries)
  - Wikipedia             (international squad lists + player pages for appearances)

How appearances are scraped:
  For each player on a national squad page, Wikipedia links to their individual
  player page. Each player page contains a career statistics table with a row
  for the current season showing appearances across all competitions. We follow
  that link and parse the most recent season's total appearances.

Scoring formula:
  weighted_score = club_elo × sqrt(apps / max_apps_in_dataset)

  The square root softening means a player on half the max appearances still
  contributes ~71% of their club Elo, rather than 50% (linear).
  Players with no apps data found fall back to unweighted club Elo.

Requirements:
    pip install playwright thefuzz python-Levenshtein requests beautifulsoup4 pandas
    python -m playwright install chromium

Usage:
    python international_squad_index.py

Outputs:
    club_ratings.csv        - All clubs + Elo from worldclubratings.com
    squads.csv              - Raw player + club + appearances per nation
    squads_with_elo.csv     - Player-level data with Elo assignments & weighted scores
    squad_index.csv         - Final ranked table of all nations
"""

import time, re, sys
import pandas as pd
import requests
from bs4 import BeautifulSoup
from thefuzz import process as fuzz_process
from playwright.sync_api import sync_playwright

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Players at clubs not found in the database are assigned this Elo score.
# worldclubratings.com covers 2000+ top-tier clubs across 174 countries.
# Clubs outside the DB are typically semi-professional or amateur.
# The global median club Elo is ~1450; top clubs ~1900-2060.
# 1100 = conservative floor for genuinely unranked clubs.
FLOOR_ELO = 1100

# Fuzzy match sensitivity (0-100). 85 handles most naming variants
# (e.g. "FC Barcelona" vs "Barcelona", "Man United" vs "Manchester United").
FUZZY_THRESHOLD = 85

# ─────────────────────────────────────────────────────────────────────────────
# ALL FIFA MEMBER NATIONS → Wikipedia page title
# Covers all 6 confederations: UEFA, CONMEBOL, CONCACAF, CAF, AFC, OFC
# Page titles use underscores and match Wikipedia's URL structure.
# ─────────────────────────────────────────────────────────────────────────────

INTERNATIONAL_TEAMS = {
    # UEFA (55)
    "Albania":          "Albania_national_football_team",
    "Andorra":          "Andorra_national_football_team",
    "Armenia":          "Armenia_national_football_team",
    "Austria":          "Austria_national_football_team",
    "Azerbaijan":       "Azerbaijan_national_football_team",
    "Belarus":          "Belarus_national_football_team",
    "Belgium":          "Belgium_national_football_team",
    "Bosnia-Herz.":     "Bosnia_and_Herzegovina_national_football_team",
    "Bulgaria":         "Bulgaria_national_football_team",
    "Croatia":          "Croatia_national_football_team",
    "Cyprus":           "Cyprus_national_football_team",
    "Czech Republic":   "Czech_Republic_national_football_team",
    "Denmark":          "Denmark_national_football_team",
    "England":          "England_national_football_team",
    "Estonia":          "Estonia_national_football_team",
    "Faroe Islands":    "Faroe_Islands_national_football_team",
    "Finland":          "Finland_national_football_team",
    "France":           "France_national_football_team",
    "Georgia":          "Georgia_national_football_team",
    "Germany":          "Germany_national_football_team",
    "Gibraltar":        "Gibraltar_national_football_team",
    "Greece":           "Greece_national_football_team",
    "Hungary":          "Hungary_national_football_team",
    "Iceland":          "Iceland_national_football_team",
    "Israel":           "Israel_national_football_team",
    "Italy":            "Italy_national_football_team",
    "Kazakhstan":       "Kazakhstan_national_football_team",
    "Kosovo":           "Kosovo_national_football_team",
    "Latvia":           "Latvia_national_football_team",
    "Liechtenstein":    "Liechtenstein_national_football_team",
    "Lithuania":        "Lithuania_national_football_team",
    "Luxembourg":       "Luxembourg_national_football_team",
    "Malta":            "Malta_national_football_team",
    "Moldova":          "Moldova_national_football_team",
    "Montenegro":       "Montenegro_national_football_team",
    "Netherlands":      "Netherlands_national_football_team",
    "North Macedonia":  "North_Macedonia_national_football_team",
    "Northern Ireland": "Northern_Ireland_national_football_team",
    "Norway":           "Norway_national_football_team",
    "Poland":           "Poland_national_football_team",
    "Portugal":         "Portugal_national_football_team",
    "Republic of Ireland": "Republic_of_Ireland_national_football_team",
    "Romania":          "Romania_national_football_team",
    "Russia":           "Russia_national_football_team",
    "San Marino":       "San_Marino_national_football_team",
    "Scotland":         "Scotland_national_football_team",
    "Serbia":           "Serbia_national_football_team",
    "Slovakia":         "Slovakia_national_football_team",
    "Slovenia":         "Slovenia_national_football_team",
    "Spain":            "Spain_national_football_team",
    "Sweden":           "Sweden_national_football_team",
    "Switzerland":      "Switzerland_national_football_team",
    "Turkey":           "Turkey_national_football_team",
    "Ukraine":          "Ukraine_national_football_team",
    "Wales":            "Wales_national_football_team",

    # CONMEBOL (10)
    "Argentina":        "Argentina_national_football_team",
    "Bolivia":          "Bolivia_national_football_team",
    "Brazil":           "Brazil_national_football_team",
    "Chile":            "Chile_national_football_team",
    "Colombia":         "Colombia_national_football_team",
    "Ecuador":          "Ecuador_national_football_team",
    "Paraguay":         "Paraguay_national_football_team",
    "Peru":             "Peru_national_football_team",
    "Uruguay":          "Uruguay_national_football_team",
    "Venezuela":        "Venezuela_national_football_team",

    # CONCACAF (41)
    "Anguilla":         "Anguilla_national_football_team",
    "Antigua & Barbuda": "Antigua_and_Barbuda_national_football_team",
    "Aruba":            "Aruba_national_football_team",
    "Bahamas":          "Bahamas_national_football_team",
    "Barbados":         "Barbados_national_football_team",
    "Belize":           "Belize_national_football_team",
    "Bermuda":          "Bermuda_national_football_team",
    "British VI":       "British_Virgin_Islands_national_football_team",
    "Canada":           "Canada_men%27s_national_soccer_team",
    "Cayman Islands":   "Cayman_Islands_national_football_team",
    "Costa Rica":       "Costa_Rica_national_football_team",
    "Cuba":             "Cuba_national_football_team",
    "Curaçao":          "Cura%C3%A7ao_national_football_team",
    "Dominican Rep.":   "Dominican_Republic_national_football_team",
    "Dominica":         "Dominica_national_football_team",
    "El Salvador":      "El_Salvador_national_football_team",
    "French Guiana":    "French_Guiana_national_football_team",
    "Grenada":          "Grenada_national_football_team",
    "Guadeloupe":       "Guadeloupe_national_football_team",
    "Guatemala":        "Guatemala_national_football_team",
    "Guyana":           "Guyana_national_football_team",
    "Haiti":            "Haiti_national_football_team",
    "Honduras":         "Honduras_national_football_team",
    "Jamaica":          "Jamaica_national_football_team",
    "Martinique":       "Martinique_national_football_team",
    "Mexico":           "Mexico_national_football_team",
    "Montserrat":       "Montserrat_national_football_team",
    "Nicaragua":        "Nicaragua_national_football_team",
    "Panama":           "Panama_national_football_team",
    "Puerto Rico":      "Puerto_Rico_national_football_team",
    "Saint Kitts & N.": "Saint_Kitts_and_Nevis_national_football_team",
    "Saint Lucia":      "Saint_Lucia_national_football_team",
    "Saint Martin":     "Saint_Martin_national_football_team",
    "St Vincent & G.":  "Saint_Vincent_and_the_Grenadines_national_football_team",
    "Sint Maarten":     "Sint_Maarten_national_football_team",
    "Suriname":         "Suriname_national_football_team",
    "Trinidad & Tobago": "Trinidad_and_Tobago_national_football_team",
    "Turks & Caicos":   "Turks_and_Caicos_Islands_national_football_team",
    "USA":              "United_States_men%27s_national_soccer_team",
    "US Virgin Islands": "United_States_Virgin_Islands_national_football_team",

    # CAF (54)
    "Algeria":          "Algeria_national_football_team",
    "Angola":           "Angola_national_football_team",
    "Benin":            "Benin_national_football_team",
    "Botswana":         "Botswana_national_football_team",
    "Burkina Faso":     "Burkina_Faso_national_football_team",
    "Burundi":          "Burundi_national_football_team",
    "Cameroon":         "Cameroon_national_football_team",
    "Cape Verde":       "Cape_Verde_national_football_team",
    "Central African Rep.": "Central_African_Republic_national_football_team",
    "Chad":             "Chad_national_football_team",
    "Comoros":          "Comoros_national_football_team",
    "Congo":            "Republic_of_the_Congo_national_football_team",
    "DR Congo":         "DR_Congo_national_football_team",
    "Djibouti":         "Djibouti_national_football_team",
    "Egypt":            "Egypt_national_football_team",
    "Equatorial Guinea": "Equatorial_Guinea_national_football_team",
    "Eritrea":          "Eritrea_national_football_team",
    "Eswatini":         "Eswatini_national_football_team",
    "Ethiopia":         "Ethiopia_national_football_team",
    "Gabon":            "Gabon_national_football_team",
    "Gambia":           "Gambia_national_football_team",
    "Ghana":            "Ghana_national_football_team",
    "Guinea":           "Guinea_national_football_team",
    "Guinea-Bissau":    "Guinea-Bissau_national_football_team",
    "Ivory Coast":      "Ivory_Coast_national_football_team",
    "Kenya":            "Kenya_national_football_team",
    "Lesotho":          "Lesotho_national_football_team",
    "Liberia":          "Liberia_national_football_team",
    "Libya":            "Libya_national_football_team",
    "Madagascar":       "Madagascar_national_football_team",
    "Malawi":           "Malawi_national_football_team",
    "Mali":             "Mali_national_football_team",
    "Mauritania":       "Mauritania_national_football_team",
    "Mauritius":        "Mauritius_national_football_team",
    "Morocco":          "Morocco_national_football_team",
    "Mozambique":       "Mozambique_national_football_team",
    "Namibia":          "Namibia_national_football_team",
    "Niger":            "Niger_national_football_team",
    "Nigeria":          "Nigeria_national_football_team",
    "Rwanda":           "Rwanda_national_football_team",
    "São Tomé & Príncipe": "S%C3%A3o_Tom%C3%A9_and_Pr%C3%ADncipe_national_football_team",
    "Senegal":          "Senegal_national_football_team",
    "Seychelles":       "Seychelles_national_football_team",
    "Sierra Leone":     "Sierra_Leone_national_football_team",
    "Somalia":          "Somalia_national_football_team",
    "South Africa":     "South_Africa_national_football_team",
    "South Sudan":      "South_Sudan_national_football_team",
    "Sudan":            "Sudan_national_football_team",
    "Tanzania":         "Tanzania_national_football_team",
    "Togo":             "Togo_national_football_team",
    "Tunisia":          "Tunisia_national_football_team",
    "Uganda":           "Uganda_national_football_team",
    "Zambia":           "Zambia_national_football_team",
    "Zimbabwe":         "Zimbabwe_national_football_team",

    # AFC (47)
    "Afghanistan":      "Afghanistan_national_football_team",
    "Australia":        "Australia_national_football_team",
    "Bahrain":          "Bahrain_national_football_team",
    "Bangladesh":       "Bangladesh_national_football_team",
    "Bhutan":           "Bhutan_national_football_team",
    "Brunei":           "Brunei_national_football_team",
    "Cambodia":         "Cambodia_national_football_team",
    "China":            "China_national_football_team",
    "Chinese Taipei":   "Chinese_Taipei_national_football_team",
    "Guam":             "Guam_national_football_team",
    "Hong Kong":        "Hong_Kong_national_football_team",
    "India":            "India_national_football_team",
    "Indonesia":        "Indonesia_national_football_team",
    "Iran":             "Iran_national_football_team",
    "Iraq":             "Iraq_national_football_team",
    "Japan":            "Japan_national_football_team",
    "Jordan":           "Jordan_national_football_team",
    "Kuwait":           "Kuwait_national_football_team",
    "Kyrgyzstan":       "Kyrgyzstan_national_football_team",
    "Laos":             "Laos_national_football_team",
    "Lebanon":          "Lebanon_national_football_team",
    "Macau":            "Macau_national_football_team",
    "Malaysia":         "Malaysia_national_football_team",
    "Maldives":         "Maldives_national_football_team",
    "Mongolia":         "Mongolia_national_football_team",
    "Myanmar":          "Myanmar_national_football_team",
    "Nepal":            "Nepal_national_football_team",
    "North Korea":      "North_Korea_national_football_team",
    "Northern Mariana Is.": "Northern_Mariana_Islands_national_football_team",
    "Oman":             "Oman_national_football_team",
    "Pakistan":         "Pakistan_national_football_team",
    "Palestine":        "Palestine_national_football_team",
    "Philippines":      "Philippines_national_football_team",
    "Qatar":            "Qatar_national_football_team",
    "Saudi Arabia":     "Saudi_Arabia_national_football_team",
    "Singapore":        "Singapore_national_football_team",
    "South Korea":      "South_Korea_national_football_team",
    "Sri Lanka":        "Sri_Lanka_national_football_team",
    "Syria":            "Syria_national_football_team",
    "Tajikistan":       "Tajikistan_national_football_team",
    "Thailand":         "Thailand_national_football_team",
    "Timor-Leste":      "Timor-Leste_national_football_team",
    "Turkmenistan":     "Turkmenistan_national_football_team",
    "UAE":              "United_Arab_Emirates_national_football_team",
    "Uzbekistan":       "Uzbekistan_national_football_team",
    "Vietnam":          "Vietnam_national_football_team",
    "Yemen":            "Yemen_national_football_team",

    # OFC (11)
    "American Samoa":   "American_Samoa_national_football_team",
    "Cook Islands":     "Cook_Islands_national_football_team",
    "Fiji":             "Fiji_national_football_team",
    "New Caledonia":    "New_Caledonia_national_football_team",
    "New Zealand":      "New_Zealand_national_football_team",
    "Papua New Guinea": "Papua_New_Guinea_national_football_team",
    "Samoa":            "Samoa_national_football_team",
    "Solomon Islands":  "Solomon_Islands_national_football_team",
    "Tahiti":           "Tahiti_national_football_team",
    "Tonga":            "Tonga_national_football_team",
    "Vanuatu":          "Vanuatu_national_football_team",
}

CONFEDERATION_MAP = {
    "Albania": "UEFA", "Andorra": "UEFA", "Armenia": "UEFA", "Austria": "UEFA",
    "Azerbaijan": "UEFA", "Belarus": "UEFA", "Belgium": "UEFA", "Bosnia-Herz.": "UEFA",
    "Bulgaria": "UEFA", "Croatia": "UEFA", "Cyprus": "UEFA", "Czech Republic": "UEFA",
    "Denmark": "UEFA", "England": "UEFA", "Estonia": "UEFA", "Faroe Islands": "UEFA",
    "Finland": "UEFA", "France": "UEFA", "Georgia": "UEFA", "Germany": "UEFA",
    "Gibraltar": "UEFA", "Greece": "UEFA", "Hungary": "UEFA", "Iceland": "UEFA",
    "Israel": "UEFA", "Italy": "UEFA", "Kazakhstan": "UEFA", "Kosovo": "UEFA",
    "Latvia": "UEFA", "Liechtenstein": "UEFA", "Lithuania": "UEFA", "Luxembourg": "UEFA",
    "Malta": "UEFA", "Moldova": "UEFA", "Montenegro": "UEFA", "Netherlands": "UEFA",
    "North Macedonia": "UEFA", "Northern Ireland": "UEFA", "Norway": "UEFA",
    "Poland": "UEFA", "Portugal": "UEFA", "Republic of Ireland": "UEFA",
    "Romania": "UEFA", "Russia": "UEFA", "San Marino": "UEFA", "Scotland": "UEFA",
    "Serbia": "UEFA", "Slovakia": "UEFA", "Slovenia": "UEFA", "Spain": "UEFA",
    "Sweden": "UEFA", "Switzerland": "UEFA", "Turkey": "UEFA", "Ukraine": "UEFA",
    "Wales": "UEFA",
    "Argentina": "CONMEBOL", "Bolivia": "CONMEBOL", "Brazil": "CONMEBOL",
    "Chile": "CONMEBOL", "Colombia": "CONMEBOL", "Ecuador": "CONMEBOL",
    "Paraguay": "CONMEBOL", "Peru": "CONMEBOL", "Uruguay": "CONMEBOL",
    "Venezuela": "CONMEBOL",
    "Anguilla": "CONCACAF", "Antigua & Barbuda": "CONCACAF", "Aruba": "CONCACAF",
    "Bahamas": "CONCACAF", "Barbados": "CONCACAF", "Belize": "CONCACAF",
    "Bermuda": "CONCACAF", "British VI": "CONCACAF", "Canada": "CONCACAF",
    "Cayman Islands": "CONCACAF", "Costa Rica": "CONCACAF", "Cuba": "CONCACAF",
    "Curaçao": "CONCACAF", "Dominican Rep.": "CONCACAF", "Dominica": "CONCACAF",
    "El Salvador": "CONCACAF", "French Guiana": "CONCACAF", "Grenada": "CONCACAF",
    "Guadeloupe": "CONCACAF", "Guatemala": "CONCACAF", "Guyana": "CONCACAF",
    "Haiti": "CONCACAF", "Honduras": "CONCACAF", "Jamaica": "CONCACAF",
    "Martinique": "CONCACAF", "Mexico": "CONCACAF", "Montserrat": "CONCACAF",
    "Nicaragua": "CONCACAF", "Panama": "CONCACAF", "Puerto Rico": "CONCACAF",
    "Saint Kitts & N.": "CONCACAF", "Saint Lucia": "CONCACAF", "Saint Martin": "CONCACAF",
    "St Vincent & G.": "CONCACAF", "Sint Maarten": "CONCACAF", "Suriname": "CONCACAF",
    "Trinidad & Tobago": "CONCACAF", "Turks & Caicos": "CONCACAF", "USA": "CONCACAF",
    "US Virgin Islands": "CONCACAF",
    "Algeria": "CAF", "Angola": "CAF", "Benin": "CAF", "Botswana": "CAF",
    "Burkina Faso": "CAF", "Burundi": "CAF", "Cameroon": "CAF", "Cape Verde": "CAF",
    "Central African Rep.": "CAF", "Chad": "CAF", "Comoros": "CAF", "Congo": "CAF",
    "DR Congo": "CAF", "Djibouti": "CAF", "Egypt": "CAF", "Equatorial Guinea": "CAF",
    "Eritrea": "CAF", "Eswatini": "CAF", "Ethiopia": "CAF", "Gabon": "CAF",
    "Gambia": "CAF", "Ghana": "CAF", "Guinea": "CAF", "Guinea-Bissau": "CAF",
    "Ivory Coast": "CAF", "Kenya": "CAF", "Lesotho": "CAF", "Liberia": "CAF",
    "Libya": "CAF", "Madagascar": "CAF", "Malawi": "CAF", "Mali": "CAF",
    "Mauritania": "CAF", "Mauritius": "CAF", "Morocco": "CAF", "Mozambique": "CAF",
    "Namibia": "CAF", "Niger": "CAF", "Nigeria": "CAF", "Rwanda": "CAF",
    "São Tomé & Príncipe": "CAF", "Senegal": "CAF", "Seychelles": "CAF",
    "Sierra Leone": "CAF", "Somalia": "CAF", "South Africa": "CAF",
    "South Sudan": "CAF", "Sudan": "CAF", "Tanzania": "CAF", "Togo": "CAF",
    "Tunisia": "CAF", "Uganda": "CAF", "Zambia": "CAF", "Zimbabwe": "CAF",
    "Afghanistan": "AFC", "Australia": "AFC", "Bahrain": "AFC", "Bangladesh": "AFC",
    "Bhutan": "AFC", "Brunei": "AFC", "Cambodia": "AFC", "China": "AFC",
    "Chinese Taipei": "AFC", "Guam": "AFC", "Hong Kong": "AFC", "India": "AFC",
    "Indonesia": "AFC", "Iran": "AFC", "Iraq": "AFC", "Japan": "AFC",
    "Jordan": "AFC", "Kuwait": "AFC", "Kyrgyzstan": "AFC", "Laos": "AFC",
    "Lebanon": "AFC", "Macau": "AFC", "Malaysia": "AFC", "Maldives": "AFC",
    "Mongolia": "AFC", "Myanmar": "AFC", "Nepal": "AFC", "North Korea": "AFC",
    "Northern Mariana Is.": "AFC", "Oman": "AFC", "Pakistan": "AFC",
    "Palestine": "AFC", "Philippines": "AFC", "Qatar": "AFC", "Saudi Arabia": "AFC",
    "Singapore": "AFC", "South Korea": "AFC", "Sri Lanka": "AFC", "Syria": "AFC",
    "Tajikistan": "AFC", "Thailand": "AFC", "Timor-Leste": "AFC",
    "Turkmenistan": "AFC", "UAE": "AFC", "Uzbekistan": "AFC", "Vietnam": "AFC",
    "Yemen": "AFC",
    "American Samoa": "OFC", "Cook Islands": "OFC", "Fiji": "OFC",
    "New Caledonia": "OFC", "New Zealand": "OFC", "Papua New Guinea": "OFC",
    "Samoa": "OFC", "Solomon Islands": "OFC", "Tahiti": "OFC", "Tonga": "OFC",
    "Vanuatu": "OFC",
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Scrape World Club Ratings
# ─────────────────────────────────────────────────────────────────────────────

def scrape_club_ratings() -> pd.DataFrame:
    """
    Scrapes the full men's Elo club rankings from worldclubratings.com.
    Uses Playwright to render the JS page, and intercepts network traffic
    to capture any underlying CSV data files.
    Returns DataFrame: rank, club, country, elo
    """
    print("\n[1/3] Scraping World Club Ratings...")
    url = "http://worldclubratings.com/rankings/elo_men/index.html"
    records = []
    captured_csv = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        def handle_response(response):
            if response.status == 200 and ".csv" in response.url:
                print(f"  Captured data file: {response.url}")
                try:
                    body = response.body()
                    captured_csv.append(body)
                except Exception:
                    pass

        page.on("response", handle_response)
        print(f"  Loading: {url}")
        page.goto(url, timeout=45000, wait_until="networkidle")
        time.sleep(5)

        if captured_csv:
            import io
            df = pd.read_csv(io.StringIO(captured_csv[0].decode("utf-8")))
            print(f"  {len(df)} clubs loaded from CSV")
            browser.close()
            return df

        # Fall back to parsing rendered HTML
        content = page.content()
        browser.close()

    soup = BeautifulSoup(content, "html.parser")
    for table in soup.find_all("table"):
        for row in table.find_all("tr")[1:]:
            cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
            if len(cols) < 4:
                continue
            try:
                rank = int(re.sub(r"\D", "", cols[0]))
            except ValueError:
                continue
            numbers = [c for c in cols if re.match(r"^\d{3,4}$", c.replace(",", ""))]
            texts   = [c for c in cols if len(c) > 2 and not re.match(r"^[\d\+\-\(\)]+$", c)]
            if len(texts) >= 2 and numbers:
                records.append({
                    "rank":    rank,
                    "club":    texts[0],
                    "country": texts[1],
                    "elo":     int(numbers[0].replace(",", "")),
                })

    if not records:
        raise RuntimeError(
            "No club data extracted from worldclubratings.com.\n"
            "The page may require manual interaction. Try:\n"
            "  1. Open http://worldclubratings.com/rankings/elo_men/ in Chrome\n"
            "  2. Save the full page as 'club_ratings_page.html'\n"
            "  3. Re-run this script with LOAD_FROM_FILE = 'club_ratings_page.html'"
        )

    df = pd.DataFrame(records).drop_duplicates(subset="club")
    print(f"  {len(df)} clubs extracted from HTML")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Scrape Wikipedia Squad Pages + Player Pages for Appearances
# ─────────────────────────────────────────────────────────────────────────────

def current_season_label() -> str:
    """
    Returns the Wikipedia career stats season label for the current season.
    Wikipedia uses en-dash format e.g. '2025–26'.
    Football seasons start in July/August, so from July onward it's YYYY–YY+1.
    """
    from datetime import date
    today = date.today()
    if today.month >= 7:
        return f"{today.year}\u2013{str(today.year + 1)[-2:]}"
    else:
        return f"{today.year - 1}\u2013{str(today.year)[-2:]}"


def get_player_appearances(player_url: str, session: requests.Session) -> int | None:
    """
    Follows a Wikipedia player page link and extracts total club appearances
    for the current season from the career statistics table.

    Wikipedia career stats tables have rows per season with columns for each
    competition (League, Cup, Europe, Total). We read the 'Total' apps column
    for the current season row. Falls back to the most recent season row if
    the current season isn't listed yet (e.g. newly promoted players).

    Returns integer appearances, or None if the table can't be parsed.
    """
    try:
        resp = session.get(player_url, timeout=15)
        resp.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    season_label = current_season_label()

    for table in soup.find_all("table", class_=re.compile("wikitable")):
        header_row = table.find("tr")
        if not header_row:
            continue
        col_texts = [th.get_text(strip=True).lower()
                     for th in header_row.find_all(["th", "td"])]

        if "season" not in col_texts:
            continue

        season_idx = col_texts.index("season")

        # Locate the Total apps column — Wikipedia labels it "Total" with
        # an apps sub-column. We find the last column with "apps" or the
        # rightmost numeric apps column after season.
        # Strategy: find column indices of all headers containing "apps",
        # then prefer the one furthest right (most likely to be "Total Apps").
        apps_idxs = [i for i, h in enumerate(col_texts)
                     if re.search(r"^apps?$|^mps?$|^pld$|^played$|^matches$", h)]

        # Also look for a "total" section — Wikipedia often has grouped headers
        # where "Total" spans multiple columns; the apps sub-column of Total
        # is what we want. We approximate by taking the last apps column.
        target_apps_idx = apps_idxs[-1] if apps_idxs else None
        if target_apps_idx is None:
            continue

        all_rows = table.find_all("tr")[1:]
        target_row = None
        most_recent_row = None

        for row in all_rows:
            cells = row.find_all(["td", "th"])
            if len(cells) <= season_idx:
                continue
            raw = cells[season_idx].get_text(strip=True)
            # Normalise various dash characters Wikipedia uses
            normalised = re.sub(r"[\u2013\u2014\-\u2212]", "\u2013", raw)
            target_norm = re.sub(r"[\u2013\u2014\-\u2212]", "\u2013", season_label)

            if normalised == target_norm:
                target_row = cells
                break
            if re.match(r"^\d{4}", raw):  # any season row
                most_recent_row = cells

        row_to_use = target_row or most_recent_row
        if not row_to_use:
            continue

        if target_apps_idx < len(row_to_use):
            val = re.sub(r"\[.*?\]", "", row_to_use[target_apps_idx].get_text(strip=True)).strip()
            if re.match(r"^\d+$", val):
                return int(val)

    return None


def get_wikipedia_squad(nation: str, page_title: str,
                        session: requests.Session) -> list[dict]:
    """
    Fetches a national team squad from Wikipedia, then follows each player's
    hyperlink to their individual Wikipedia page to get current-season
    club appearances.

    Returns list of dicts: nation, player, club, player_url, apps
    """
    url = f"https://en.wikipedia.org/wiki/{page_title}"

    try:
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
    except Exception as e:
        print(f"  WARNING [{nation}]: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    players = []

    for table in soup.find_all("table", class_=re.compile("wikitable")):
        header_row = table.find("tr")
        if not header_row:
            continue
        col_headers = [th.get_text(strip=True).lower()
                       for th in header_row.find_all(["th", "td"])]

        has_club   = any("club" in h for h in col_headers)
        has_player = any(h in ("player", "name") for h in col_headers)
        if not (has_club and has_player):
            continue

        club_idx = next((i for i, h in enumerate(col_headers) if "club" in h), None)
        name_idx = next((i for i, h in enumerate(col_headers)
                         if h in ("player", "name")), None)
        if club_idx is None or name_idx is None:
            continue

        for row in table.find_all("tr")[1:]:
            cells = row.find_all(["td", "th"])
            if len(cells) <= max(club_idx, name_idx):
                continue

            name_cell = cells[name_idx]
            player    = re.sub(r"\[.*?\]|\(.*?\)|\*", "",
                               name_cell.get_text(strip=True)).strip()
            club      = re.sub(r"\[.*?\]|\(.*?\)|\*", "",
                               cells[club_idx].get_text(strip=True)).strip()

            if not (player and club and len(player) > 1 and club.lower() != "club"):
                continue

            # Extract player Wikipedia URL from the hyperlink in the name cell
            link = name_cell.find("a", href=True)
            player_url = None
            if link and link["href"].startswith("/wiki/"):
                player_url = "https://en.wikipedia.org" + link["href"]

            players.append({
                "nation":     nation,
                "player":     player,
                "club":       club,
                "player_url": player_url,
                "apps":       None,  # filled in next pass
            })

    return players


def scrape_all_squads(teams: dict) -> pd.DataFrame:
    """
    Scrapes squad data for every nation, then follows player page links
    to retrieve current-season club appearances.
    """
    print(f"\n[2/3] Scraping Wikipedia squad pages for {len(teams)} nations...")
    session = requests.Session()
    session.headers.update({"User-Agent": "SquadQualityBot/1.0 (academic research)"})

    all_players = []
    failed = []

    # Pass 1: collect squad lists + player URLs
    for i, (nation, page_title) in enumerate(teams.items(), 1):
        players = get_wikipedia_squad(nation, page_title, session)
        status  = f"{len(players)} players" if players else "NO DATA"
        print(f"  [{i:>3}/{len(teams)}] {nation:<25} {status}")
        if players:
            all_players.extend(players)
        else:
            failed.append(nation)
        time.sleep(0.4)  # polite crawl rate

    if failed:
        print(f"\n  Nations with no squad data ({len(failed)}):")
        for n in failed:
            print(f"    - {n}")

    total_players = len(all_players)
    with_urls     = sum(1 for p in all_players if p["player_url"])
    print(f"\n  Total: {total_players} players across "
          f"{len(set(p['nation'] for p in all_players))} nations")
    print(f"  Players with Wikipedia page links: {with_urls} / {total_players}")

    # Pass 2: follow player page links to get current-season appearances
    print(f"\n  Fetching player pages for appearances data...")
    apps_found = 0
    for i, player in enumerate(all_players, 1):
        if player["player_url"]:
            apps = get_player_appearances(player["player_url"], session)
            if apps is not None:
                player["apps"] = apps
                apps_found += 1
        # Progress every 100 players
        if i % 100 == 0:
            print(f"    [{i:>5}/{total_players}] apps found so far: {apps_found}")
        time.sleep(0.2)  # polite — we're hitting many more pages now

    print(f"\n  Appearances data retrieved: {apps_found} / {total_players} players "
          f"({apps_found/total_players*100:.1f}%)")

    df = pd.DataFrame(all_players)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Match Clubs & Build Index
# ─────────────────────────────────────────────────────────────────────────────

def build_index(squads_df: pd.DataFrame,
                ratings_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Joins squad data to club Elo ratings, applies appearances weighting,
    aggregates per nation, and produces the final ranked index.

    Weighted score formula:
        weighted_elo = club_elo × sqrt(apps / max_apps)

    Square root softening: a player on 50% of max apps contributes 71%
    of their club Elo (not 50%), avoiding over-penalising rotation players.
    Players with no apps data use unweighted club Elo (fallback).
    """
    print("\n[3/3] Matching clubs and building index...")

    club_list   = ratings_df["club"].tolist()
    club_to_elo = dict(zip(ratings_df["club"], ratings_df["elo"]))

    matched_clubs, matched_elos, match_types = [], [], []

    for _, row in squads_df.iterrows():
        raw = row["club"]

        # 1. Exact match
        if raw in club_to_elo:
            matched_clubs.append(raw)
            matched_elos.append(club_to_elo[raw])
            match_types.append("exact")
            continue

        # 2. Fuzzy match
        result = fuzz_process.extractOne(raw, club_list)
        if result and result[1] >= FUZZY_THRESHOLD:
            matched_clubs.append(result[0])
            matched_elos.append(club_to_elo[result[0]])
            match_types.append("fuzzy")
        else:
            # 3. Floor score
            matched_clubs.append(None)
            matched_elos.append(FLOOR_ELO)
            match_types.append("floor")

    squads_df = squads_df.copy()
    squads_df["matched_club"] = matched_clubs
    squads_df["club_elo"]     = matched_elos
    squads_df["match_type"]   = match_types

    # Apply appearances weighting
    max_apps = squads_df["apps"].max()
    if pd.isna(max_apps) or max_apps == 0:
        print("  WARNING: No appearances data found — using unweighted Elo scores")
        squads_df["weighted_elo"] = squads_df["club_elo"]
        squads_df["apps_weight"]  = 1.0
    else:
        import numpy as np
        print(f"  Max appearances in dataset: {int(max_apps)}")
        print(f"  Current season label: {current_season_label()}")
        # Weight = sqrt(apps / max_apps); fallback to 1.0 if no apps data
        squads_df["apps_weight"] = squads_df["apps"].apply(
            lambda a: float(np.sqrt(a / max_apps)) if pd.notna(a) and a > 0 else 1.0
        )
        squads_df["weighted_elo"] = squads_df["club_elo"] * squads_df["apps_weight"]
        apps_coverage = squads_df["apps"].notna().mean() * 100
        print(f"  Apps weighting applied to {apps_coverage:.1f}% of players")

    # Match diagnostics
    summary     = squads_df["match_type"].value_counts()
    pct_matched = (1 - (summary.get("floor", 0) / len(squads_df))) * 100
    print(f"\n  Club match summary:")
    for k, v in summary.items():
        print(f"    {k:<8}: {v:>5} ({v/len(squads_df)*100:.1f}%)")
    print(f"  Overall club match rate: {pct_matched:.1f}%")

    unmatched = (squads_df[squads_df["match_type"] == "floor"]
                 [["nation","player","club"]].drop_duplicates())
    if len(unmatched):
        print(f"\n  Top unmatched clubs (showing first 30):")
        top_unmatched = (squads_df[squads_df["match_type"] == "floor"]
                         .groupby("club").size().sort_values(ascending=False).head(30))
        for club, cnt in top_unmatched.items():
            print(f"    {club:<45} ({cnt} players)")

    # Aggregate to nation level
    agg = (
        squads_df.groupby("nation")
        .agg(
            avg_weighted_elo = ("weighted_elo", "mean"),
            avg_club_elo     = ("club_elo", "mean"),
            median_club_elo  = ("club_elo", "median"),
            max_club_elo     = ("club_elo", "max"),
            avg_apps         = ("apps", "mean"),
            players_counted  = ("player", "count"),
            pct_elite        = ("club_elo", lambda x: (x >= 1800).mean() * 100),
            pct_floor        = ("match_type", lambda x: (x == "floor").mean() * 100),
            pct_apps_found   = ("apps", lambda x: x.notna().mean() * 100),
        )
        .reset_index()
    )

    # Add confederation
    agg["confederation"] = agg["nation"].map(CONFEDERATION_MAP)

    # Sort by weighted Elo (primary ranking metric)
    agg = (agg.sort_values("avg_weighted_elo", ascending=False)
              .reset_index(drop=True))
    agg.insert(0, "rank", agg.index + 1)
    agg = agg.round(1)

    return agg, squads_df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  International Squad Quality Index — Global Edition")
    print(f"  Nations: {len(INTERNATIONAL_TEAMS)} | Floor Elo: {FLOOR_ELO}")
    print("=" * 60)

    # Step 1
    ratings_df = scrape_club_ratings()
    ratings_df.to_csv("club_ratings.csv", index=False)
    print(f"  Saved: club_ratings.csv ({len(ratings_df)} clubs)")

    # Step 2
    squads_df = scrape_all_squads(INTERNATIONAL_TEAMS)
    if len(squads_df) == 0:
        print("ERROR: No squad data retrieved. Check your internet connection.")
        sys.exit(1)
    squads_df.to_csv("squads.csv", index=False)
    print(f"  Saved: squads.csv ({len(squads_df)} players)")

    # Step 3
    index_df, detail_df = build_index(squads_df, ratings_df)
    index_df.to_csv("squad_index.csv", index=False)
    detail_df.to_csv("squads_with_elo.csv", index=False)

    # Print results — top 50
    print("\n" + "=" * 90)
    print("  RESULTS: International Squad Quality Index (Top 50)")
    print("  Ranked by: Avg Weighted Elo (club Elo × √(apps/max_apps))")
    print("=" * 90)
    print(f"{'Rk':<5}{'Nation':<22}{'Conf':<10}{'Wtd Elo':<10}"
          f"{'Raw Elo':<10}{'Max Elo':<10}{'%Elite':<9}{'Avg Apps':<10}{'Players'}")
    print("-" * 90)
    for _, row in index_df.head(50).iterrows():
        avg_apps_str = f"{row['avg_apps']:.1f}" if pd.notna(row['avg_apps']) else "N/A"
        print(
            f"{int(row['rank']):<5}"
            f"{row['nation']:<22}"
            f"{str(row.get('confederation','')):<10}"
            f"{row['avg_weighted_elo']:<10.1f}"
            f"{row['avg_club_elo']:<10.1f}"
            f"{row['max_club_elo']:<10.0f}"
            f"{row['pct_elite']:<9.1f}"
            f"{avg_apps_str:<10}"
            f"{int(row['players_counted'])}"
        )

    # Confederation summary
    print("\n" + "=" * 50)
    print("  CONFEDERATION AVERAGES")
    print("=" * 50)
    conf_summary = (
        index_df.groupby("confederation")
        .agg(nations=("nation","count"),
             avg_elo=("avg_club_elo","mean"),
             top_nation=("nation","first"))
        .sort_values("avg_elo", ascending=False)
        .round(1)
    )
    print(conf_summary.to_string())

    print("\nFiles saved:")
    print("  club_ratings.csv      — All clubs + Elo from worldclubratings.com")
    print("  squads.csv            — Raw squad lists from Wikipedia")
    print("  squads_with_elo.csv   — Player-level data with Elo assignments")
    print("  squad_index.csv       — Final ranked table (all nations)")


if __name__ == "__main__":
    main()