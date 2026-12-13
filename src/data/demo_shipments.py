"""Fictional shipments for the tracking workspace."""

SHIPMENTS = {
    "MA-1042": {
        "carrier": "Atlas Colis (démo)",
        "initial_scan": 2,
        "estimate": "14 décembre · 14 h – 18 h",
        "stops": [
            {"city": "Casablanca", "point": [-7.5898, 33.5731],
             "status": "Colis pris en charge", "time": "13 décembre · 08:15"},
            {"city": "Mohammedia", "point": [-7.3849, 33.6861],
             "status": "Départ du centre de tri", "time": "13 décembre · 10:40"},
            {"city": "Bouznika", "point": [-7.1597, 33.7895],
             "status": "En transit", "time": "13 décembre · 12:20"},
            {"city": "Témara", "point": [-6.9237, 33.9287],
             "status": "En cours de livraison", "time": "14 décembre · 14:10"},
            {"city": "Rabat", "point": [-6.8498, 34.0209],
             "status": "Livré", "time": "14 décembre · 15:32"},
        ],
    },
    "MA-1087": {
        "carrier": "Atlas Colis (démo)",
        "initial_scan": 1,
        "estimate": "13 décembre · 16 h – 19 h",
        "stops": [
            {"city": "Casablanca", "point": [-7.5898, 33.5731],
             "status": "Colis pris en charge", "time": "13 décembre · 09:05"},
            {"city": "Bouskoura", "point": [-7.6487, 33.4498],
             "status": "En cours de livraison", "time": "13 décembre · 13:30"},
            {"city": "Errahma", "point": [-7.7467, 33.5447],
             "status": "Colis proche de la destination", "time": "13 décembre · 16:20"},
            {"city": "Dar Bouazza", "point": [-7.8356, 33.5142],
             "status": "Livré", "time": "13 décembre · 17:05"},
        ],
    },
}
