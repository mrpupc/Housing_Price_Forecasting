import pandas as pd
import numpy as np
import re
import ast
from rapidfuzz import fuzz, process

def transform(df):
    df = df.copy()

    df = df.drop_duplicates()

    def group_status(s):
        CATEGORY_KEYWORDS = {
            "OFF MARKET": [
                "sold", "closed", "recently sold"
            ],
            "FOR RENT": [
                "for rent", "apartment for rent", "condo for rent"
            ],
            "ACTIVE": [
                "active", "a active", "active contingent", "active option",
                "active under contract", "active with contingencies",
                "active with contract", "active backup", "temporary active",
                "for sale", "new construction", "new", "price change", "back on market",
                "listing extended", "re activated", "reactivated"
            ],
            "UNDER CONTRACT": [
                "under contract", "uc", "u under contract", "contract",
                "contract p", "option pending", "option contract",
                "pending", "p pending sale", "pending sale", "pending inspection",
                "pending continue to show", "pending taking backups",
                "pending w cont", "pending w escape clause",
                "pending with contingencies", "pending offer approval",
                "pending do not show", "pending sh", "pending in",
                "pending continue to show financing", "pending bring backup",
                "pending backups wanted", "pending w insp finance",
                "under contract show", "under contract showing",
                "under contract backups", "under contract taking back up offers",
                "under contract no show", "accepted offer", "backup contract",
                "backup", "accepting backups", "contingent finance and inspection",
                "due diligence period", "contingent lien holder release",
                "contingent escape", "ct insp inspection contingency", "contingency 48 hr",
                "contingent no show", "contingent sale of home", "contingent financing",
                "lease purchase", "lease purchase pending"
            ],
            "AUCTION_FORECLOSURE": [
                "auction", "auction active", "pre foreclosure", "pre foreclosure auction",
                "foreclosure", "foreclosed", "contingent foreclosure"
            ],
            "COMING SOON": [
                "coming soon"
            ],
        }

        FUZZ_THRESHOLD = 80

        if pd.isna(s):
            return s
        
        s = str(s).lower().strip()
        s = re.sub(r'[^a-z0-9\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()

        # Жёсткое совпадение
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(s == kw for kw in keywords):
                return category

        # Fuzzy matching
        best_category = None
        best_score = 0

        for category, keywords in CATEGORY_KEYWORDS.items():
            match, score, _ = process.extractOne(
                s, keywords, scorer=fuzz.token_set_ratio
            )
            if score > best_score:
                best_score = score
                best_category = category

        if best_score >= FUZZ_THRESHOLD:
            return best_category

        return None

    df['Status group'] = df['status'].apply(group_status)

    df = df.drop(columns=["status"])
    df = df.dropna(subset=["Status group"])

    def group_pool(df):
        return (
            df['private pool']
            .fillna(df['PrivatePool'])
            .astype(str).str.lower().str.strip()
            .eq('yes')
            .astype(int)
        )

    df['Private Pool'] = group_pool(df)

    df = df.drop(columns=['private pool', 'PrivatePool'])

    def clean_propertyType(s):
        if pd.isna(s):
            return []
        
        s = str(s).lower().strip()
        s = re.sub(r'[^a-z0-9\s,]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        
        parts = [part.strip() for part in s.split(',') if part.strip()]
        return parts

    def fuzzy_match(token, mapping, threshold=85):
        candidates = []
        for key, values in mapping.items():
            match, score, _ = process.extractOne(token, values, scorer=fuzz.partial_ratio)
            if score >= threshold:
                candidates.append((key, score))
        if not candidates:
            return None
        return max(candidates, key=lambda x: x[1])[0]

    TYPE_KEYWORDS = {
        "single family": [
            "single family","singlefamily","singlefamilyresidence","single detached","detached","one story",
            "1 story","2 story","2 stories","3 stories","4 floors","garden zero lot line","patio home",
            "cluster home","coach carriage","carriage house","lake house","farm house","farmhouse",
            "rancher","bungalow ranch","raised ranch","high ranch","split entry","split level",
            "tri level","quad level","bi level","bilevel", "straight thru","dwelling w separate living area"
        ],

        "condo": [
            "condo","condominium","condo unit","condo townhome","condominium single level","condominium 2 levels",
            "condominium 3 levels","apartment condo townhouse","2 unit condo","garden apartment","low rise",
            "mid rise","high rise","hi rise","less than 4 floors","4 floors","penthouse"
        ],

        "townhouse": [
            "townhouse","townhome","row home","attached","end unit","attached duplex","attached or 1 2 duplex",
            "side by side","attached row","townhouse style","townhome style"
        ],

        "multi family": [
            "multi family","multi family home","multiplex","multi level","multi generational","duplex",
            "triplex","fourplex","4 plex","5 9 units","10 units","multiple occupancy"
        ],

        "coop": [
            "coop","co op","cooperative"
        ],

        "manufactured": [
            "manufactured home","manufactured house","manufactured single wide","manufactured double wide","mobile home",
            "mobile manufactured","mfd mobile home","modular prefab","single wide mobile with land"
        ],

        "apartment": [
            "apartment","apartment building","studio","loft","loft with bedrooms","garden apartment"
        ]
    }

    def get_type(parts):
        if not parts:
            return None
        for token in parts:
            match = fuzzy_match(token, TYPE_KEYWORDS)
            if match:
                return match
        return None

    STYLE_KEYWORDS = {
        "colonial": [
            "colonial","center hall","cape cod colonial","colonial revival","colonial georgian","colonial tudor"
        ],

        "ranch": [
            "ranch","rancher","raised ranch","high ranch","ranch house","ranch one story","ranch two story",
            "split ranch"
        ],

        "craftsman": [
            "craftsman","arts crafts","arts & crafts","craftsman bungalow","craftsman ranch"
        ],

        "bungalow": [
            "bungalow","bungalow ranch","bungalow craftsman","bungalow cottage"
        ],

        "cottage": [
            "cottage","cottage camp","cabin cottage","country cottage"
        ],

        "contemporary": [
            "contemporary","contemporary modern","modern contemporary","urban contemporary","northwestern contemporary",
            "mountain contemporary","rustic contemporary"
        ],

        "mediterranean": [
            "mediterranean","spanish mediterranean","mediterranean spanish","santa barbara tuscan","tuscan"
        ],

        "tudor": [
            "tudor","tudor provincial","tudor revival"
        ],

        "victorian": [
            "victorian","victorian federal","victorian craftsman","victorian tudor","historic victorian"
        ],

        "cape cod": [
            "cape cod","cape","cape cottage"
        ],

        "modern": [
            "modern","modernist","modern architecture","modern farmhouse","modern ranch"
        ],

        "historic": [
            "historic","historic older","historical","historical conservation district",
            "designated historical home","historic vintage"
        ],

        "french": [
            "french","french provincial","french province","french mediterranean","french georgian"
        ],

        "spanish": [
            "spanish","spanish southwestern","spanish mediterranean","old spanish"
        ],

        "european": [
            "european","european farmhouse","european modern"
        ],

        "prairie": [
            "prairie","prairie style"
        ]
    }

    def get_style(parts):
        if not parts:
            return None
        for token in parts:
            match = fuzzy_match(token, STYLE_KEYWORDS)
            if match:
                return match
        return None

    FLOORS_KEYWORDS = {
        1: ["1 story", "one story", "1 stories"],
        2: ["2 story", "two story", "2 stories", "bi"],
        3: ["3 story", "three story", "3 stories"],
        4: ["4 story", "four story", "4 stories"],
        5: ["5 story", "five story", "5 stories"],
        6: ["6 story", "six story", "6 stories"],
        7: ["7 story", "seven story", "7 stories"],
        8: ["8 story", "eight story", "8 stories"],
    }


    def get_floors(parts):
        if not parts:
            return None
        for token in parts:
            match = fuzzy_match(token, FLOORS_KEYWORDS)
            if match:
                return match
        return None

    STATUS_KEYWORDS = {
        "custom": [
            "custom","custom home","custom built"
        ],

        "historic": [
            "historic","historic older","historical","historical conservation district","designated historical home",
            "historic vintage"
        ],

        "vacation": [
            "vacation home","resort property","coastal","coastal beach home","lake house","key west",
            "key west coastal"
        ],

        "elevated": [
            "elevated","stilt house","raised","post and beam"
        ],

        "loft": [
            "loft","loft with bedrooms","loft balcony"
        ],

        "patio": [
            "patio","patio home","courtyard"
        ],

        "garden": [
            "garden home","garden zero lot line","garden apartment"
        ],

        "texas hill country": [
            "texas hill country"
        ],

        "warehouse": [
            "warehouse","converted dwelling","converted"
        ],

        "coach carriage": [
            "coach carriage","carriage house"
        ],

        "farm": [
            "farm house","farmhouse","farm ranch","farm ranch house","farms ranches","farmhouse national folk"
        ],

        "multi generational": [
            "multi generational"
        ],

        "resort": [
            "resort property"
        ],

        "other special": [
            "other see remarks","other style","other arch see remarks","other"
        ]
    }

    def get_status(parts):
        if not parts:
            return None
        for token in parts:
            match = fuzzy_match(token, STATUS_KEYWORDS)
            if match:
                return match
        return None

    df['propertyType_clean'] = df['propertyType'].apply(clean_propertyType)
    df["Type"] = df["propertyType_clean"].apply(get_type)
    df["Style"] = df["propertyType_clean"].apply(get_style)
    df["Floors"] = df["propertyType_clean"].apply(get_floors)
    df["Status"] = df["propertyType_clean"].apply(get_status)

    df = df.drop(columns=["propertyType", "propertyType_clean"])

    def clean_adress(s):
        if pd.isna(s):
            return None
        
        s = str(s).lower().strip()

        # убрать спецсимволы
        s = re.sub(r'[^a-z0-9\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()

        if "mls" in s or "plan" in s or "unit" in s:
            return None

        #номер дома + название улицы
        m = re.match(r"^\d+\s+(.*)$", s)
        if not m:
            return None

        street = m.group(1).strip()

        # номера квартир
        street = re.sub(r"\b\d+[a-z]?\b$", "", street).strip()

        # это не улица
        if re.fullmatch(r"\d+", street):
            return None

        # минимальная длина для улицы
        if len(street) < 3:
            return None

        return street

    df["street"] = df["street"].apply(clean_adress)

    def clean_bath(value):
        if value is None:
            return 0
        
        s = str(value).strip().lower()

        if s in ["nan", "—", "--", "~", "", "sq. ft."]:
            return 0

        # поиск запятой
        match = re.search(r"\d+[.,]?\d*", s)
        if not match:
            return 0

        num_str = match.group()

        # Заменяем запятую на точку
        num_str = num_str.replace(",", ".")

        try:
            num = float(num_str)
        except:
            return 0

        # Округляем дробные
        num = int(num)

        # Фильтр нереалистичных значений
        if num > 20:
            return 0

        return num

    df["Baths"] = df["baths"].apply(clean_bath)

    df = df.drop(columns=["baths"])

    def extract_homefacts(df, col="homeFacts"):
        target_keys = [
            "Year built",
            "Remodeled year",
            "Heating",
            "Cooling",
            "Parking",
            "lotsize",
            "Price/sqft"
        ]
        
        def clean_lotsize(val):
            if not val:
                return None
            val = str(val)

            # убрать любые варианты sqft
            val = re.sub(r"(sq\.?\s*ft\.?|sf)", "", val, flags=re.IGNORECASE)

            # убрать запятые и пробелы
            val = val.replace(",", "").strip()

            return float(val) if re.fullmatch(r"\d+(\.\d+)?", val) else None

        def clean_price(val):
            if not val:
                return None
            val = str(val)
            val = val.replace("$", "").replace("/sqft", "").strip()
            return float(val) if val.replace(".", "", 1).isdigit() else None

        def parse_one(row):
            if pd.isna(row):
                return {k: None for k in target_keys}

            try:
                data = ast.literal_eval(row)
            except:
                return {k: None for k in target_keys}

            facts = data.get("atAGlanceFacts", [])
            out = {}

            for k in target_keys:
                val = next((f["factValue"] for f in facts if f.get("factLabel") == k), None)
                if val in ("", None):
                    out[k] = None
                    continue

                val = str(val).strip()

                if k == "lotsize":
                    out[k] = clean_lotsize(val)
                elif k == "Price/sqft":
                    out[k] = clean_price(val)
                else:
                    out[k] = val

            return out

        extracted = df[col].apply(parse_one).apply(pd.Series)

        df = pd.concat([df, extracted], axis=1)

        df = df.drop(columns=[col])

        return df

    df = extract_homefacts(df)

    def extract_fireplace(df, col="fireplace"):

        def parse(val):
            # пропуски
            if pd.isna(val):
                return pd.Series({"Fireplace": 0, "Fireplace_type": None})
            
            s = str(val).lower().strip()
            
            # Not Applicable
            if "applicable" in s:
                return pd.Series({"Fireplace": 0, "Fireplace_type": None})
            
            # определяем наличие камина
            has_fp = any(kw in s for kw in ["fireplace", "fire", "wood", "gas", "electric"])
            
            if not has_fp:
                return pd.Series({"Fireplace": 0, "Fireplace_type": None})
            
            # тип камина
            if "gas" in s:
                fp_type = "gas"
            elif "wood" in s:
                fp_type = "wood"
            elif "electric" in s:
                fp_type = "electric"
            else:
                fp_type = None
            
            return pd.Series({"Fireplace": 1, "Fireplace_type": fp_type})
        
        extracted = df[col].apply(parse)
        df = pd.concat([df, extracted], axis=1)
        df = df.drop(columns=[col])

        return df

    df = extract_fireplace(df)

    def clean_city(val):
        if pd.isna(val):
            return None
        
        s = str(val).lower()
        s = re.sub(r"[.,\-]", " ", s)
        s = " ".join(s.split())
        
        return s

    df["city"] = df["city"].apply(clean_city)

    def extract_school(df, col="schools"):

        def parse(row):
            # Пропуски
            if row is None or pd.isna(row):
                return pd.Series({
                    "num_school": 0,
                    "avg_rating_school": None,
                    "best_rating_school": None,
                    "min_distance_school": None,
                    "max_distance_school": None,
                    "has_high_school": 0,
                    "has_private_school": 0
                })
            
            # Если строка
            if isinstance(row, str):
                try:
                    row = ast.literal_eval(row)
                except:
                    return pd.Series({
                        "num_school": 0,
                        "avg_rating_school": None,
                        "best_rating_school": None,
                        "min_distance_school": None,
                        "max_distance_school": None,
                        "has_high_school": 0,
                        "has_private_school": 0
                    })
            
            # Если не список
            if not isinstance(row, list) or len(row) == 0:
                return pd.Series({
                    "num_school": 0,
                    "avg_rating_school": None,
                    "best_rating_school": None,
                    "min_distance_school": None,
                    "max_distance_school": None,
                    "has_high_school": 0,
                    "has_private_school": 0
                })
            
            entry = row[0]
            
            # Если не словарь
            if not isinstance(entry, dict):
                return pd.Series({
                    "num_school": 0,
                    "avg_rating_school": None,
                    "best_rating_school": None,
                    "min_distance_school": None,
                    "max_distance_school": None,
                    "has_high_school": 0,
                    "has_private_school": 0
                })
            
            names = entry.get("name", []) or []
            ratings = entry.get("rating", []) or []
            distances = entry.get("data", {}).get("Distance", []) or []
            grades = entry.get("data", {}).get("Grades", []) or []
            

            # Количество школ
            num_school = len(names)
            
            # Рейтинги
            clean_ratings = []
            for r in ratings:
                if not r:
                    continue
                r = str(r)
                if "NR" in r or "None" in r:
                    continue
                r = r.replace("/10", "")
                if r.isdigit():
                    clean_ratings.append(int(r))
            avg_rating = round(float(np.mean(clean_ratings)), 1) if clean_ratings else None
            best_rating = max(clean_ratings) if clean_ratings else None
            
            # Дистанции
            clean_dist = []
            for d in distances:
                if not d:
                    continue
                d = d.lower().replace("mi", "").replace(" ", "")
                try:
                    clean_dist.append(float(d))
                except:
                    pass
            
            min_distance = min(clean_dist) if clean_dist else None
            max_distance = max(clean_dist) if clean_dist else None
            
            # High school
            has_high_school = any(
                isinstance(g, str) and "9" in g
                for g in grades
            )

            # Private school
            has_private_school = any(
                isinstance(n, str) and ("private" in n.lower() or "academy" in n.lower())
                for n in names
            )
            
            return pd.Series({
                "num_school": num_school,
                "avg_rating_school": avg_rating,
                "best_rating_school": best_rating,
                "min_distance_school": min_distance,
                "max_distance_school": max_distance,
                "has_high_school": int(has_high_school),
                "has_private_school": int(has_private_school)
            })
        
        extracted = df[col].apply(parse)
        df = pd.concat([df, extracted], axis=1)
        df = df.drop(columns=[col])
        
        return df

    df = extract_school(df)

    def extract_sqft(val):
        if pd.isna(val):
            return 0
        
        s = str(val).lower() 
        s = re.sub(r"[^0-9,]", "", s)
        s = s.replace(",", "")
        
        if s.isdigit():
            return float(s)
        
        return 0

    df["sqft"] = df["sqft"].apply(extract_sqft)

    def extract_beds(value):
        if value is None or pd.isna(value):
            return 0
        
        s = str(value).strip().lower()

        # мусор
        bad_words = ["bath", "baths", "acre", "acres", "sqft"]
        if any(w in s for w in bad_words):
            # если в строке есть число
            match = re.search(r"\d+[.,]?\d*", s)
            if not match:
                return 0
        else:
            match = re.search(r"\d+[.,]?\d*", s)
            if not match:
                return 0

        num_str = match.group().replace(",", ".")
        
        try:
            num = float(num_str)
        except:
            return 0

        num = int(num)

        # фильтр нереалистичных значений
        if num < 0 or num > 20:
            return 0

        return num

    df["Beds"] = df["beds"].apply(extract_beds)
    df = df.drop(columns=["beds"])

    df = df.dropna(subset=["state"])

    def clean_flor(df):
        word_map = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "eleven": 11,
            "twelve": 12,
            "thirteen": 13,
            "fourteen": 14,
            "fifteen": 15,
            "sixteen": 16,
            "seventeen": 17,
            "eighteen": 18,
            "nineteen": 19,
            "twenty": 20
        }

        def extract_num(val):
            if val is None or pd.isna(val):
                return 0
            
            s = str(val).strip().lower()

            # словесные значения
            for w, num in word_map.items():
                if w in s:
                    return num

            # ищем число
            match = re.search(r"\d+[.,]?\d*", s)
            if not match:
                return 0

            num_str = match.group().replace(",", ".")
            try:
                num = float(num_str)
            except:
                return 0

            if num == 0:
                return 0

            # фильтр нереалистичных значений
            if num > 20:
                return 0

            return num

        # очищаем оба признака
        df["stories_clean"] = df["stories"].apply(extract_num)
        df["floors_clean"] = df["Floors"].apply(extract_num)

        df["Flor join"] = df["stories_clean"].combine_first(df["floors_clean"])

        # удаляем исходные и временные столбцы
        df = df.drop(columns=["stories", "Floors", "stories_clean", "floors_clean"])

        return df

    df = clean_flor(df)

    def clean_MlsId(df):
        def clean_val(v):
            if v is None or pd.isna(v):
                return np.nan
            return str(v).strip()

        df["MlsId_clean"] = df["MlsId"].apply(clean_val)
        df["mls_id_clean"] = df["mls-id"].apply(clean_val)

        # MlsId — основной
        df["MLS id"] = df["MlsId_clean"].combine_first(df["mls_id_clean"])

        df = df.drop(columns=["MlsId", "mls-id", "MlsId_clean", "mls_id_clean"])

        return df

    df = clean_MlsId(df)

    def clean_mls_id_values(df):
        df = df.copy()

        df["MLS id"] = df["MLS id"].astype(str).str.strip().str.lower()

        bad_values = {
            "no", "no mls", "no mls #", "no mls#", "no mls id",
            "none", "nan", "", "no mls.", "no mls id#", "no mls id #",
            "no mls#", "no mls id.", "no mls id #", "no mls id#", "no mls id "
        }

        # Превращаем мусор в None
        df["MLS id"] = df["MLS id"].apply(lambda x: None if x in bad_values else x)

        return df

    df = clean_mls_id_values(df)

    df = df.dropna(subset=["MLS id"])

    def clean_target(val):
        if val is None or pd.isna(val):
            return np.nan
        
        s = str(val).strip()
        s = s.replace("$", "").replace("+", "").replace(" ", "")

        match = re.search(r"\d[\d,]*", s)
        if not match:
            return np.nan

        num = match.group().replace(",", "")

        try:
            return int(num)
        except:
            return np.nan
        
    df["target"] = df["target"].apply(clean_target)

    df = df.dropna(subset=["target"])

    def dedupe_by_quality(df, id_col="MLS id", state_col="state"):
        # считаем количество непустых значений
        df["non_null_count"] = df.notna().sum(axis=1)

        # сортируем чтобы самые полные строки были первыми
        df = (
            df.sort_values("non_null_count", ascending=False)
            .drop_duplicates(subset=[id_col, state_col], keep="first")
            .drop(columns=["non_null_count"])
        )
        return df
    
    df = dedupe_by_quality(df)

    def drop_apartments(df):
        df = df.dropna(subset=["Type"])
        df = df[df['Type'] != "apartment"]
        return df

    df = drop_apartments(df)

    def extract_heat(value):
        if value is None:
            return 0
        
        s = str(value).strip().lower()
        
        if s == "" or s == "no data" or s.replace(",", "").strip() == "":
            return 0
        
        return 1

    df["Heating"] = df["Heating"].apply(extract_heat)

    def extract_cooling(value):
        if value is None:
            return 0
        
        s = str(value).strip().lower()
        
        if (
            s == "" 
            or s == "no data" 
            or s == "none"
            or s.replace(",", "").strip() == ""
        ):
            return 0
        
        return 1

    df["Cooling"] = df["Cooling"].apply(extract_cooling)

    def extract_parking_closed(value):
        if value is None:
            return 0
        
        s = str(value).strip().lower()
        
        # Пустые строки
        if (
            s == "" 
            or s == "no data"
            or s == "none"
            or s in ["parking", "parking type", "parking desc", "parking/driveway"]
            or s.replace(",", "").strip() == ""
        ):
            return 0
        
        # Числа
        if s.isdigit():
            return 0
        
        closed_keywords = [
            "garage",
            "attached",
            "detached",
            "carport",
            "parking garage",
            "garage door opener",
            "side load garage",
            "back load garage",
            "oversized"
        ]
        
        parts = [p.strip() for p in s.split(",") if p.strip()]
        
        # RapidFuzz
        for part in parts:
            for kw in closed_keywords:
                if fuzz.partial_ratio(part, kw) >= 70:
                    return 1
        
        return 0

    df["Parking"] = df["Parking"].apply(extract_parking_closed)

    def extract_status(value):
        if value is None:
            return 0
        
        s = str(value).strip().lower()
        
        if s == "" or s == "nan" or s == "none":
            return 0
        
        return 1

    df["Status"] = df["Status"].apply(extract_status)

    def drop_no_school(df):
        df = df[df["num_school"] > 0]
        return df
    
    df = drop_no_school(df)

    def add_year_features(df, current_year=2024):
        df = df.copy()
        
        df["Year built"] = pd.to_numeric(df["Year built"], errors="coerce")
        df["Remodeled year"] = pd.to_numeric(df["Remodeled year"], errors="coerce")
        
        # Новый признак Year
        df["Year"] = df[["Year built", "Remodeled year"]].max(axis=1)
        
        # Удаляем строки
        df = df.dropna(subset=["Year"])
        
        # Возраст
        df["Age"] = current_year - df["Year"]
        
        # Категория новизны
        def age_category(age):
            if age < 5:
                return 3
            elif age < 20:
                return 2
            elif age < 50:
                return 1
            else:
                return 0
        
        df["Age category"] = df["Age"].apply(age_category)
        
        # Индекс современности
        df["Modernity index"] = 1 / (1 + df["Age"])
        
        # Удаляем старые признаки
        df = df.drop(columns=["Year built", "Remodeled year", "Year"])
        
        return df

    df = add_year_features(df)

    def fix_and_clean_lotsize(df):
        df = df.copy()

        NO_LOT_TYPES = {"condo", "multi family", "coop", "manufactured"}

        # Для типов без участка
        mask_no_lot = df["Type"].isin(NO_LOT_TYPES) & df["lotsize"].isna()
        df.loc[mask_no_lot, "lotsize"] = 0

        # Для остальных типов
        mask_should_have_lot = ~df["Type"].isin(NO_LOT_TYPES)
        df = df[~(mask_should_have_lot & (df["lotsize"].isna() | (df["lotsize"] == 0)))]

        return df

    df = fix_and_clean_lotsize(df)

    def add_price_per_sqft(df):
        df = df.copy()

        df = df[df["sqft"].notna()]
        df = df[df["sqft"] > 0]

        df["Price/sqft"] = (df["target"] / df["sqft"]).round(2)

        return df
    
    df = add_price_per_sqft(df)

    def drop_raiting(df):
        df = df[df["avg_rating_school"].notna()]
        df = df[df["best_rating_school"].notna()]
        return df
    
    df = drop_raiting(df)

    def add_location_features(df):
        df = df.copy()

        df = df.dropna(subset=["street", "city", "zipcode", "state", "target"])

        df["street avg price"] = df.groupby("street")["target"].transform("mean")

        df["city count"] = df.groupby("city")["city"].transform("count")

        df["zip avg price"] = df.groupby("zipcode")["target"].transform("mean")

        cheap_states = [
            "OH", "MI", "IN", "TN", "NC", "SC", "TX", "GA", "AZ", "FL",
            "NV", "OK", "MO", "IA", "WI", "KY", "MS"
        ]

        df["cheap state"] = df["state"].isin(cheap_states).astype(int)

        df = df.drop(columns=["street", "city", "zipcode", "state"])

        return df

    df = add_location_features(df)

    def set_column_types(df):
    
        df = df.astype({
            "sqft": "float",
            "target": "float",
            "Status group": "str",
            "Private Pool": "int",
            "Type": "str",
            "Style": "object",
            "Status": "int",
            "Baths": "int",
            "Heating": "int",
            "Cooling": "int",
            "Parking": "int",
            "lotsize": "float",
            "Price/sqft": "float",
            "Fireplace": "int",
            "Fireplace_type": "object",
            "num_school": "int",
            "avg_rating_school": "float",
            "best_rating_school": "float",
            "min_distance_school": "float",
            "max_distance_school": "float",
            "has_high_school": "int",
            "has_private_school": "int",
            "Beds": "int",
            "Flor join": "int",
            "MLS id": "str",
            "Age": "int",
            "Age category": "int",
            "Modernity index": "float",
            "street avg price": "float",
            "city count": "int",
            "zip avg price": "float",
            "cheap state": "int"
        })
        
        return df
    
    df = set_column_types(df)

    def remove_outliers_iqr(df):

        cols = ['target', 'sqft','lotsize','Price/sqft','min_distance_school','Age','num_school']
        
        for col in cols:

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            df = df[(df[col] >= lower) & (df[col] <= upper)]
        
        return df
    
    df = remove_outliers_iqr(df)

    def remove_by_threshold(df):

        df = df[df["Baths"] <= 15]
        df = df[df["max_distance_school"] <= 40]
        df = df[df["Beds"] <= 12]
        df = df[df["zip avg price"] <= 3000000]
        df = df[df["target"] > 50000]

        return df
    
    df = remove_by_threshold(df)

    def clean_categorical(df, columns, fill_value="none"):

        for col in columns:
            df[col] = (
                df[col]
                .replace({None: np.nan})
                .fillna(fill_value)
                .astype(str)
                .str.strip()
            )
        return df

    df = clean_categorical(
        df,
        columns=["Fireplace_type", "Status group", "Type", "Style"],
        fill_value="none"
    )

    df = df.drop(columns=["MLS id"])

    df = pd.get_dummies(df, columns=["Type", "Status group", "Fireplace_type", "Style"], drop_first=False)

    df = df.drop(columns=["Price/sqft"])

    df = df.drop(columns=["target"])

    return df