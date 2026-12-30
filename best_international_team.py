"""
International Squad Quality Index — Global Edition
====================================================


Ranks ALL ~210 FIFA member nations by the Elo ratings of the clubs
their players represent, weighted by current-season club appearances.

Data sources:
  - worldclubratings.com  (club Elo ratings, 2000+ clubs / 174 countries)
  - transfermarkt.com     (squad market values, top 500 clubs; blended with Elo)
  - Wikipedia             (international squad lists + player pages for appearances)

How appearances are scraped:
  For each player on a national squad page, Wikipedia links to their individual
  player page. Each player page contains a career statistics table with a row
  for the current season showing appearances across all competitions. We follow
  that link and parse the most recent season's total appearances.

Scoring formula:
  weighted_score = club_elo × apps_weight

  apps_weight anchors:
    no apps data  → 1.0  (unknown availability, treated as fully available)
    0 appearances → 0.5  (named in squad but did not play)
    1 appearance  → 0.8  (floor for any playing time)
    max_apps      → 1.0  (ever-present player)
  Between 1 and max_apps the weight scales linearly from 0.8 → 1.0.

Requirements:
    pip install thefuzz python-Levenshtein requests beautifulsoup4 pandas

Usage:
    python international_squad_index.py

Outputs:
    club_ratings.csv        - All clubs + composite Elo (worldclubratings + Transfermarkt)
    print("  club_ratings_combined.csv — WCR + TM merged: name mappings, composite Elo, percentiles")
    transfermarkt_values.csv - Raw squad market values from Transfermarkt
    squads.csv              - Raw player + club + appearances per nation
    squads_with_elo.csv     - Player-level data with Elo assignments & weighted scores
    squad_index.csv         - Final ranked table of all nations
"""

import html as html_mod
import time, re, sys
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from thefuzz import fuzz, process as fuzz_process

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Players at clubs not found in the database are assigned the minimum Elo
# from the worldclubratings.com dataset, computed at runtime in build_index().

# Fuzzy match sensitivity (0-100). Uses token_sort_ratio (sorts tokens before
# comparing), which avoids false positives from WRatio's substring boosting.
# 85 safely handles real variants (accents, FC prefix/suffix) — false positives
# with token_sort_ratio top out at ~76, so there is plenty of headroom.
FUZZY_THRESHOLD = 85

# Weight for worldclubratings Elo vs Transfermarkt squad market value in the
# composite club score. 1.0 = pure Elo; 0.0 = pure market value.
# Both metrics are converted to percentile ranks before blending, then mapped
# back to the Elo scale so the rest of the pipeline is unchanged.
COMPOSITE_ELO_WEIGHT = 0.60

# Pages to scrape from Transfermarkt (25 clubs per page = top 500 clubs).
TM_PAGES = 20

# Manual overrides: Wikipedia club name → exact DB club name.
# Required when the DB uses a different language or abbreviation and no
# algorithmic normalisation can bridge the gap.  Add new entries here as
# needed; these are checked before any fuzzy matching.
CLUB_NAME_MAP = {
    # Italian clubs — DB uses German-language names
    "Milan":                    "AC Mailand",
    "AC Milan":                 "AC Mailand",
    "Inter":                    "Inter Mailand",
    "Inter Milan":              "Inter Mailand",
    "Napoli":                   "SSC Neapel",
    "SSC Napoli":               "SSC Neapel",
    "Roma":                     "AS Rom",
    "AS Roma":                  "AS Rom",
    "Lazio":                    "Lazio Rom",
    "SS Lazio":                 "Lazio Rom",
    "Fiorentina":               "AC Florenz",
    "ACF Fiorentina":           "AC Florenz",
    "Torino":                   "FC Turin",
    "Torino FC":                "FC Turin",
    "Genoa":                    "CFC Genua",
    "Genoa CFC":                "CFC Genua",
    "Juventus":                 "Juventus Turin",
    "Atalanta":                 "Atalanta Bergamo",
    # French clubs — DB name differs from common Wikipedia usage
    "Paris Saint-Germain":      "PSG",
    "Paris SG":                 "PSG",
    "Rennes":                   "Stade Rennes",
    "Stade Rennais":            "Stade Rennes",
    "Brest":                    "Stade Brest",
    # Turkish clubs — DB appends city name
    "Fenerbahçe":               "Fenerbahçe Istanbul",
    "Galatasaray":              "Galatasaray Istanbul",
    "Beşiktaş":                 "Beşiktaş Istanbul",
    # Dutch clubs — DB appends city name
    "Ajax":                     "Ajax Amsterdam",
    # English clubs — DB uses full/formal name
    "Tottenham":                "Tottenham Hotspur",
    "Spurs":                    "Tottenham Hotspur",
    "Newcastle":                "Newcastle United",
    "West Ham":                 "West Ham United",
    "Brighton":                 "Brighton & Hove Albion",   # DB: html-unescaped
    "Wolverhampton":            "Wolverhampton Wanderers",
    "Wolves":                   "Wolverhampton Wanderers",
    "Nottingham Forest":        "Nottingham Forest",   # verify exact DB name
    # Spanish clubs
    "Betis":                    "Betis Sevilla",
    "Real Betis":               "Betis Sevilla",
    "Sevilla":                  "FC Sevilla",
    "Osasuna":                  "CA Osasuna",
    "Mallorca":                 "RCD Mallorca",
    # Force floor: clubs absent from DB that fuzzy-match incorrectly
    # None value = skip fuzzy matching and assign floor Elo instead
    "Arendal":                  None,   # Norwegian club, not in DB; fuzzy hits FC Arsenal
    "Barcelona B":              None,   # Reserve team, not in DB; fuzzy hits FC Barcelona
}

# Nation-aware overrides: (wikipedia_club_name, nation) → exact DB club name.
# Used when the same club name refers to different clubs in different countries.
NATION_CLUB_MAP: dict[tuple[str, str], str] = {
    # Al-Hilal disambiguation: Saudi Al-Hilal SFC (high Elo) vs Sudanese Al-Hilal Omdurman
    ("Al-Hilal", "Sudan"):       "Al-Hilal Omdurman",
    ("Al Hilal",  "Sudan"):      "Al-Hilal Omdurman",
    ("Al-Hilal", "Mauritania"):  "Al-Hilal Omdurman",
    ("Al Hilal",  "Mauritania"): "Al-Hilal Omdurman",
    # Barcelona disambiguation: FC Barcelona (Spain) vs Barcelona SC (Ecuador)
    # Wikipedia often omits "SC" for Ecuadorian club; "Barcelona" alone normalises to FC Barcelona
    ("Barcelona", "Venezuela"):  "Barcelona SC",
    ("Barcelona", "Ecuador"):    "Barcelona SC",
}

# Manual player-level apps overrides: (player_name, nation) -> apps count.
# Use when the Wikipedia scraper cannot parse a player's career stats table
# (e.g. table layout differs, player is on loan with 0 games shown differently).
PLAYER_APPS_OVERRIDE: dict[tuple[str, str], int] = {
    ("Khalil Ayari", "Tunisia"): 0,   # On PSG books but has not featured (0 appearances)
}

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
    The site embeds all club data as a JSON blob inside a
    <script type="application/json" data-for="rankdt"> element, so a plain
    HTTP GET + BeautifulSoup parse is sufficient — no browser required.

    JSON column order: rank, rank_change, club, country, elo, elo_change, id
    Returns DataFrame: rank, club, country, elo
    """
    import json

    print("\n[1/3] Scraping World Club Ratings...")
    url = "https://worldclubratings.com/rankings/elo_men/index.html"

    session = requests.Session()
    session.headers.update({"User-Agent": "SquadQualityBot/1.0 (academic research)"})

    print(f"  Loading: {url}")
    resp = session.get(url, timeout=30, verify=False)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    script_tag = soup.find("script", {"type": "application/json", "data-for": "rankdt"})
    if not script_tag:
        raise RuntimeError(
            "Could not find the DataTables JSON block (data-for='rankdt') on "
            f"{url}. The page structure may have changed."
        )

    payload = json.loads(script_tag.string)
    cols = payload["x"]["data"]
    # cols[0]=rank, cols[2]=club, cols[3]=country, cols[4]=elo
    ranks, clubs, countries, elos = cols[0], cols[2], cols[3], cols[4]

    records = [
        {"rank": r, "club": html_mod.unescape(c), "country": co, "elo": e}
        for r, c, co, e in zip(ranks, clubs, countries, elos)
    ]

    df = pd.DataFrame(records).drop_duplicates(subset="club")
    print(f"  {len(df)} clubs loaded from worldclubratings.com")
    return df


def _parse_market_value(text: str) -> float | None:
    """Parse Transfermarkt market value strings into € millions.

    Examples: '€1.20bn' → 1200.0,  '€456.00m' → 456.0,  '€500k' → 0.5
    """
    text = text.replace(",", "").replace("\xa0", "").strip()
    if not text or text in ("-", "0"):
        return None
    m = re.match(r"[€$£]?([\d.]+)\s*(bn|m|k)?", text, re.IGNORECASE)
    if not m:
        return None
    val  = float(m.group(1))
    unit = (m.group(2) or "m").lower()
    if unit == "bn":
        return val * 1000.0
    if unit == "k":
        return val / 1000.0
    return val


def scrape_transfermarkt_values(n_pages: int = TM_PAGES) -> pd.DataFrame:
    """
    Scrapes squad market values from transfermarkt.com/statistik/klubrangliste.

    Returns DataFrame: club, country, market_value_m (€ millions, squad total).
    Covers the top n_pages × 25 clubs by squad market value.
    Returns an empty DataFrame on failure so the pipeline continues with Elo only.
    """
    print(f"\n[1b/3] Scraping Transfermarkt squad values (top {n_pages * 25} clubs)...")
    base = "https://www.transfermarkt.com/spieler-statistik/wertvollstemannschaften/marktwertetop"
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Referer":        "https://www.transfermarkt.com/",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })

    records: list[dict] = []
    for page in range(1, n_pages + 1):
        try:
            resp = session.get(base, params={"page": page}, timeout=25)
            resp.raise_for_status()
        except Exception as e:
            print(f"  WARNING: Transfermarkt page {page} failed: {e}")
            break

        soup  = BeautifulSoup(resp.text, "html.parser")
        table = soup.find("table", class_=re.compile(r"\bitems\b"))
        if not table:
            print(f"  WARNING: Transfermarkt table not found on page {page} "
                  "(possible bot detection) — falling back to Elo-only mode")
            break

        tbody = table.find("tbody")
        rows  = tbody.find_all("tr", recursive=False) if tbody else []

        for row in rows:
            cells = row.find_all("td")
            if len(cells) < 4:
                continue

            # Club name — first <a> inside the <td class="hauptlink">
            name_td = row.find("td", class_="hauptlink")
            if not name_td:
                continue
            club_a = name_td.find("a")
            if not club_a:
                continue
            club = html_mod.unescape(club_a.get_text(strip=True))

            # Country — flag <img> title attribute
            country = ""
            flag = row.find("img", class_=re.compile(r"flaggenrahmen|flagge"))
            if flag:
                country = flag.get("title", "")

            # Market value — last <td class="rechts"> in the row
            mv_tds = row.find_all("td", class_="rechts")
            if not mv_tds:
                continue
            mv_m = _parse_market_value(mv_tds[-1].get_text(strip=True))
            if mv_m is None:
                continue

            records.append({"club": club, "country": country, "market_value_m": mv_m})

        time.sleep(0.5)

    if not records:
        print("  No Transfermarkt data retrieved — using Elo only")
        return pd.DataFrame(columns=["club", "country", "market_value_m"])

    df = pd.DataFrame(records).drop_duplicates(subset="club")
    print(f"  {len(df)} clubs loaded from Transfermarkt")
    return df


def build_composite_ratings(wcr_df: pd.DataFrame,
                             tm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges worldclubratings Elo with Transfermarkt squad market values into a
    composite club score, returned on the same Elo scale so downstream code
    is unchanged.

    Method:
      1. Match TM clubs to WCR clubs using the same name-matching pipeline.
      2. Fit a log-linear regression:  elo ≈ slope × log(market_value) + intercept
         using the matched clubs — this calibrates market value to the Elo scale.
      3. For each matched club:
             composite_elo = COMPOSITE_ELO_WEIGHT × elo
                           + (1 − COMPOSITE_ELO_WEIGHT) × predicted_elo_from_mv
      4. Clubs with no TM data retain their original Elo unchanged.

    Falls back to Elo-only if fewer than 10 clubs match or regression R² < 0.3.
    Returns wcr_df with "elo" values updated for matched clubs only.
    """
    if tm_df.empty:
        print("  No Transfermarkt data — using Elo only")
        return wcr_df

    print("\n  Building composite Elo × Market Value ratings...")
    wcr_df      = wcr_df.copy()
    wcr_df["elo"] = wcr_df["elo"].astype(float)
    club_to_elo = dict(zip(wcr_df["club"], wcr_df["elo"]))

    # ── Name-matching: map TM club names → WCR club names ─────────────────────
    _PREFIX = re.compile(
        r"^(?:FC|AFC|SC|FK|BK|IF|IFK|GIF|BSC|AS|SS|SSC|AC|CA|RCD|CF|SD|SV|US|UD)\s+",
        re.IGNORECASE,
    )
    _SUFFIX = re.compile(r"\s+(?:FC|AFC|SC|FK|BK|SFC)$", re.IGNORECASE)

    def _norm(name: str) -> str:
        n = _PREFIX.sub("", str(name).strip())
        n = _SUFFIX.sub("", n)
        return n.lower()

    norm_to_wcr: dict[str, str] = {}
    for club in wcr_df["club"]:
        if not isinstance(club, str):
            continue
        key = _norm(club)
        if key not in norm_to_wcr:
            norm_to_wcr[key] = club
    norm_keys = list(norm_to_wcr.keys())

    wcr_to_mv: dict[str, float]    = {}
    wcr_to_tm_club: dict[str, str] = {}   # WCR club name → matched TM club name

    for _, tm_row in tm_df.iterrows():
        raw = tm_row["club"]
        tm_country = tm_row.get("country", "")
        mv  = float(tm_row["market_value_m"])
        override = CLUB_NAME_MAP.get(raw)
        if override and override in club_to_elo:
            wcr_to_mv[override] = mv; wcr_to_tm_club[override] = raw; continue
        if raw in club_to_elo:
            wcr_to_mv[raw] = mv; wcr_to_tm_club[raw] = raw; continue
        raw_norm = _norm(raw)
        if raw_norm in norm_to_wcr:
            wcr_to_mv[norm_to_wcr[raw_norm]] = mv; wcr_to_tm_club[norm_to_wcr[raw_norm]] = raw; continue
        result = fuzz_process.extractOne(raw_norm, norm_keys, scorer=fuzz.token_sort_ratio)
        if result and result[1] >= FUZZY_THRESHOLD:
            wcr_to_mv[norm_to_wcr[result[0]]] = mv; wcr_to_tm_club[norm_to_wcr[result[0]]] = raw

    n_matched = len(wcr_to_mv)
    print(f"  TM clubs matched to WCR: {n_matched} / {len(tm_df)}")

    if n_matched < 10:
        print("  Too few matches — using Elo only")
        return wcr_df

    # ── Calibrate market value to Elo scale via log-linear regression ──────────
    matched_clubs = list(wcr_to_mv.keys())
    elo_vals = np.array([club_to_elo[c] for c in matched_clubs], dtype=float)
    mv_vals  = np.array([wcr_to_mv[c]  for c in matched_clubs], dtype=float)
    log_mv   = np.log(mv_vals)
    coeffs   = np.polyfit(log_mv, elo_vals, 1)          # [slope, intercept]
    pred     = np.polyval(coeffs, log_mv)
    ss_res   = np.sum((elo_vals - pred) ** 2)
    ss_tot   = np.sum((elo_vals - elo_vals.mean()) ** 2)
    r2       = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"  Regression: elo = {coeffs[0]:.1f} × log(mv) + {coeffs[1]:.1f}  (R²={r2:.3f})")

    if r2 < 0.3:
        print(f"  R²={r2:.3f} too low — regression unreliable, using Elo only")
        return wcr_df

    # ── Apply composite to matched clubs; leave all other clubs unchanged ──────
    w       = COMPOSITE_ELO_WEIGHT
    elo_idx = {club: i for i, club in enumerate(wcr_df["club"])}
    for club, mv in wcr_to_mv.items():
        if club not in elo_idx:
            continue
        elo_from_mv  = float(np.polyval(coeffs, np.log(mv)))
        composite    = round(w * club_to_elo[club] + (1 - w) * elo_from_mv, 1)
        wcr_df.at[elo_idx[club], "elo"] = composite

    print(f"  Composite applied to {n_matched} clubs "
          f"(Elo×{w:.0%} + MarketValue×{1-w:.0%})  |  "
          f"{len(wcr_df) - n_matched} clubs: Elo only (unchanged)")

    # ── Build combined lookup CSV ───────────────────────────────────────────────
    # Percentile ranks: elo_pct among all WCR clubs, mv_pct among TM-matched only
    wcr_df["elo_pct"] = wcr_df["elo"].rank(pct=True).mul(100).round(1)
    mv_series          = pd.Series(wcr_to_mv).rename("market_value_m")
    mv_pct             = mv_series.rank(pct=True).mul(100).round(1)

    tm_lookup = pd.DataFrame({
        "wcr_club":        list(wcr_to_tm_club.keys()),
        "tm_club":         list(wcr_to_tm_club.values()),
        "market_value_m":  [wcr_to_mv[c] for c in wcr_to_tm_club],
        "mv_pct":          [float(mv_pct.get(c, float('nan'))) for c in wcr_to_tm_club],
    })

    combined = (
        wcr_df[["rank", "club", "country", "elo", "elo_pct"]]
        .rename(columns={"club": "wcr_club", "country": "wcr_country",
                         "elo": "composite_elo"})
        .merge(tm_lookup, on="wcr_club", how="left")
    )
    wcr_df = wcr_df.drop(columns=["elo_pct"])

    combined.to_csv("club_ratings_combined.csv", index=False)
    print(f"  Saved: club_ratings_combined.csv ({len(combined)} clubs, {len(tm_lookup)} with TM data)")
    return wcr_df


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

    Wikipedia career stats tables use two header rows:
      Row 0: Club | Season | League | National Cup | ... | Total   (group headers)
      Row 1: Division | Apps | Goals | Apps | Goals | ... | Apps | Goals  (sub-headers)

    Because the top-level header never contains "apps", we can't use it to
    locate the Total Apps column by index. Instead we rely on the fact that
    career stats tables always end with Total Apps | Total Goals — so the
    second-to-last cell in any data row is Total Apps.

    A second complication: "continuation" rows (same club, next season) omit
    the Club cell, so the Season value sits at index 0 rather than 1. We
    therefore search the first three cells of every row for the season label.

    Returns integer appearances, or None if the table can't be parsed.
    """
    try:
        resp = session.get(player_url, timeout=15)
        resp.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    season_label = current_season_label()
    target_norm = re.sub(r"[\u2013\u2014\-\u2212]", "\u2013", season_label)

    for table in soup.find_all("table", class_=re.compile("wikitable")):
        rows = table.find_all("tr")
        if len(rows) < 3:
            continue

        # Confirm this is a career stats table: "season" appears in row 0 or 1
        has_season = False
        data_start = 0
        for ri in range(min(3, len(rows))):
            hdrs = [c.get_text(strip=True).lower()
                    for c in rows[ri].find_all(["th", "td"])]
            if "season" in hdrs:
                has_season = True
                data_start = ri + 1
                # Skip a sub-header row (contains "apps" / "division")
                if data_start < len(rows):
                    sub = [c.get_text(strip=True).lower()
                           for c in rows[data_start].find_all(["th", "td"])]
                    if "apps" in sub or "division" in sub:
                        data_start += 1
                break

        if not has_season:
            continue

        target_row = None
        most_recent_row = None

        for row in rows[data_start:]:
            cells = row.find_all(["td", "th"])
            if len(cells) < 3:
                continue

            # Search cells 0-2 for the season label (handles first-club and
            # continuation rows, which place season at different indices)
            for si in range(min(3, len(cells))):
                raw = cells[si].get_text(strip=True)
                normalised = re.sub(r"[\u2013\u2014\-\u2212]", "\u2013", raw)
                if normalised == target_norm:
                    target_row = cells
                    break
                # Track any season row (YYYY–YY pattern) as fallback
                if re.match(r"^\d{4}[\u2013\u2014\-\u2212]", raw):
                    most_recent_row = cells

            if target_row:
                break

        row_to_use = target_row or most_recent_row
        if not row_to_use or len(row_to_use) < 2:
            continue

        # Total Apps is always the second-to-last cell; Total Goals is last.
        val = re.sub(r"\[.*?\]", "", row_to_use[-2].get_text(strip=True)).strip()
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
    floor_elo   = int(ratings_df["elo"].min())
    print(f"  Floor Elo (min in DB): {floor_elo}")

    # Normalised lookup: strip common prefixes (FC, SC, AS, AC, …) and the
    # " FC"/" SC" suffix from DB names so "Arsenal" matches "FC Arsenal" etc.
    # We keep the first (highest-ranked) entry when normalisation creates a collision.
    _PREFIX = re.compile(
        r"^(?:FC|AFC|SC|FK|BK|IF|IFK|GIF|BSC|AS|SS|SSC|AC|CA|RCD|CF|SD|SV|US|UD)\s+",
        re.IGNORECASE,
    )
    _SUFFIX = re.compile(r"\s+(?:FC|AFC|SC|FK|BK|SFC)$", re.IGNORECASE)

    def _norm(name: str) -> str:
        n = _PREFIX.sub("", name.strip())
        n = _SUFFIX.sub("", n)
        return n.lower()

    norm_to_db: dict[str, str] = {}
    for club in club_list:          # list is ranked; first entry wins on collision
        if not isinstance(club, str):
            continue
        key = _norm(club)
        if key not in norm_to_db:
            norm_to_db[key] = club

    norm_club_keys = list(norm_to_db.keys())

    matched_clubs, matched_elos, match_types = [], [], []

    for _, row in squads_df.iterrows():
        raw = row["club"]

        if not isinstance(raw, str):
            matched_clubs.append(None)
            matched_elos.append(floor_elo)
            match_types.append("floor")
            continue

        # 0. Nation-aware override (same club name, different country)
        nation_key = (raw, row["nation"])
        if nation_key in NATION_CLUB_MAP:
            db_club = NATION_CLUB_MAP[nation_key]
            matched_clubs.append(db_club)
            matched_elos.append(club_to_elo[db_club])
            match_types.append("override")
            continue

        # 1. Manual override (None → force floor, bypassing fuzzy)
        if raw in CLUB_NAME_MAP:
            override = CLUB_NAME_MAP[raw]
            if override is None:
                matched_clubs.append(None)
                matched_elos.append(floor_elo)
                match_types.append("floor")
                continue
            if override in club_to_elo:
                matched_clubs.append(override)
                matched_elos.append(club_to_elo[override])
                match_types.append("override")
                continue

        # 2. Exact match
        if raw in club_to_elo:
            matched_clubs.append(raw)
            matched_elos.append(club_to_elo[raw])
            match_types.append("exact")
            continue

        # 3. Normalised exact match (handles FC/SC/AS prefix differences)
        raw_norm = _norm(raw)
        if raw_norm in norm_to_db:
            db_club = norm_to_db[raw_norm]
            matched_clubs.append(db_club)
            matched_elos.append(club_to_elo[db_club])
            match_types.append("norm")
            continue

        # 4. Fuzzy match on normalised names (token_sort_ratio, no substring boost)
        result = fuzz_process.extractOne(raw_norm, norm_club_keys,
                                         scorer=fuzz.token_sort_ratio)
        if result and result[1] >= FUZZY_THRESHOLD:
            db_club = norm_to_db[result[0]]
            matched_clubs.append(db_club)
            matched_elos.append(club_to_elo[db_club])
            match_types.append("fuzzy")
        else:
            # 5. Floor
            matched_clubs.append(None)
            matched_elos.append(floor_elo)
            match_types.append("floor")

    squads_df = squads_df.copy()
    squads_df["matched_club"] = matched_clubs
    squads_df["club_elo"]     = matched_elos
    squads_df["match_type"]   = match_types

    # Apply manual player-level apps overrides before weighting
    # Note: apps column contains TOTAL club appearances (all competitions) as
    # scraped from Wikipedia career stats tables — not league-only games.
    override_count = 0
    for (player_name, nation), override_apps in PLAYER_APPS_OVERRIDE.items():
        mask = (squads_df["player"] == player_name) & (squads_df["nation"] == nation)
        if mask.any():
            squads_df.loc[mask, "apps"] = override_apps
            override_count += 1
    if override_count:
        print(f"  Applied {override_count} manual player apps override(s)")

    # Apply appearances weighting
    #
    # Formula (three fixed anchors, linear between the last two):
    #   no data  → 1.0   (unknown availability; treated as fully available)
    #   0 apps   → 0.5   (in squad but didn't play)
    #   1 app    → 0.8   (floor for any playing time)
    #   max_apps → 1.0   (ever-present player)
    #   in between: linear  0.8 + 0.2 × (apps − 1) / (max_apps − 1)
    max_apps = squads_df["apps"].max()
    if pd.isna(max_apps) or max_apps == 0:
        print("  WARNING: No appearances data found — using unweighted Elo scores")
        squads_df["weighted_elo"] = squads_df["club_elo"]
        squads_df["apps_weight"]  = 1.0
    else:
        print(f"  Max appearances in dataset: {int(max_apps)}")
        print(f"  Current season label: {current_season_label()}")
        span = max(max_apps - 1, 1)   # denominator; guards against max_apps == 1

        def _apps_weight(a) -> float:
            if pd.isna(a):
                return 1.0                          # no data → unpenalised
            if a == 0:
                return 0.5                          # in squad, zero minutes
            return min(0.8 + 0.2 * (a - 1) / span, 1.0)   # 1 app→0.8, max→1.0

        squads_df["apps_weight"] = squads_df["apps"].apply(_apps_weight)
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
    print(f"  Nations: {len(INTERNATIONAL_TEAMS)}")
    print("=" * 60)

    # Step 1a — World Club Ratings (Elo)
    ratings_df = scrape_club_ratings()

    # Step 1b — Transfermarkt (squad market values) + composite Elo
    tm_df      = scrape_transfermarkt_values()
    if not tm_df.empty:
        tm_df.to_csv("transfermarkt_values.csv", index=False)
        print(f"  Saved: transfermarkt_values.csv ({len(tm_df)} clubs)")
    ratings_df = build_composite_ratings(ratings_df, tm_df)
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
    print("  club_ratings.csv          — All clubs + composite Elo (WCR + Transfermarkt)")
    print("  transfermarkt_values.csv  — Raw squad market values from Transfermarkt")
    print("  squads.csv                — Raw squad lists from Wikipedia")
    print("  squads_with_elo.csv       — Player-level data with Elo assignments")
    print("  squad_index.csv           — Final ranked table (all nations)")


if __name__ == "__main__":
    main()