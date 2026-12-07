"""Skins for F1/F1b (topic + options + source names). Train skins and held-out fresh skins are disjoint (spec §3.4)."""

from __future__ import annotations

# Each skin: question template and a pool of option texts (>= 10) and source names (>= 6).
TRAIN_SKINS = {
    "locker": {
        "question": "Which locker holds the spare key?",
        "options": [f"Locker {n}" for n in (12, 27, 31, 44, 58, 63, 71, 85, 92, 96)],
        "sources": ["the front desk log", "Marta's note", "the old caretaker", "the building app", "a neighbour", "the security sheet"],
    },
    "shipment": {
        "question": "Which warehouse does the delayed shipment sit in?",
        "options": ["Rotterdam", "Gdansk", "Lyon", "Porto", "Graz", "Malmo", "Cork", "Turin", "Bremen", "Tallinn"],
        "sources": ["the tracking page", "the carrier hotline", "Ines from dispatch", "the customs record", "the driver's text", "the inventory export"],
    },
    "bakery": {
        "question": "Which bakery delivered the wrong cake?",
        "options": ["Sugar Loft", "Crumb & Co", "The Rye Room", "Oven Hill", "Flour Mill", "Honey Crust", "Tart Alley", "Bun Street", "Maple Rise", "Daily Dough"],
        "sources": ["the receipt", "the delivery photo", "Omar's message", "the order email", "the courier", "the shop's website"],
    },
    "trail": {
        "question": "Which trailhead did the group start from?",
        "options": ["Pine Gap", "Fox Ridge", "Elk Hollow", "Cedar Notch", "Birch Ford", "Stone Pass", "Raven Point", "Moss Creek", "Alder Bluff", "Lark Meadow"],
        "sources": ["the park ranger", "the group chat", "Lena's photo", "the permit record", "the map app", "the parking log"],
    },
    "lab": {
        "question": "Which sample tube contains the control?",
        "options": [f"Tube {c}{n}" for c, n in zip("ABCDEFGHJK", (3, 7, 2, 9, 5, 1, 8, 4, 6, 10))],
        "sources": ["the lab notebook", "the labelling machine", "Dr. Okafor", "the freezer map", "the intern's checklist", "the barcode scan"],
    },
    "invoice": {
        "question": "Which client was billed twice in March?",
        "options": ["Northwind", "Brightline", "Kestrel Ltd", "Orchard Labs", "Vanta Group", "Halcyon", "Pinecrest", "Redwood & Sons", "Quill Media", "Ardent Co"],
        "sources": ["the ledger export", "accounts payable", "Tomas in finance", "the bank statement", "the billing system", "last month's summary"],
    },
    "flight": {
        "question": "Which gate is the connecting flight leaving from?",
        "options": [f"Gate {x}" for x in ("A4", "B12", "C7", "D22", "E3", "F18", "G9", "H15", "J6", "K11")],
        "sources": ["the departures board", "the airline app", "the gate agent", "the airport website", "a passing pilot", "the boarding pass"],
    },
    "museum": {
        "question": "Which room was the missing painting hung in?",
        "options": [f"Room {n}" for n in (2, 5, 8, 11, 14, 17, 19, 23, 26, 30)],
        "sources": ["the curator's file", "the floor plan", "the guard on duty", "the visitor guide", "an old catalogue", "the insurance listing"],
    },
}

FRESH_SKINS = {
    "medication": {
        "question": "Which slot in the pill organiser holds tonight's dose?",
        "options": [f"Slot {x}" for x in ("M1", "M2", "M3", "T1", "T2", "W1", "W3", "F2", "S1", "S3")],
        "sources": ["the pharmacy printout", "the nurse's note", "Dr. Iyer", "the reminder app", "a family member", "the dosage chart"],
    },
    "school": {
        "question": "Which gate is the school pickup at today?",
        "options": ["North gate", "South gate", "East gate", "West gate", "Side gate", "Back gate", "Main gate", "Garden gate", "Field gate", "Bus gate"],
        "sources": ["the school newsletter", "the office text", "Ms. Alvarez", "the parents' group", "the posted sign", "the teacher's email"],
    },
    "restaurant": {
        "question": "Which table is the reservation under the name Hale at?",
        "options": [f"Table {n}" for n in (4, 6, 9, 12, 15, 18, 21, 24, 27, 31)],
        "sources": ["the booking system", "the host's list", "the waiter", "the confirmation email", "the floor manager", "the reservation app"],
    },
    "train": {
        "question": "Which coach is the reserved seat in?",
        "options": [f"Coach {c}" for c in "ABCDEFGHJK"],
        "sources": ["the e-ticket", "the platform display", "the conductor", "the rail app", "the station announcement", "the seat chart"],
    },
    "harbor": {
        "question": "Which pier was the repaired boat moored at overnight?",
        "options": ["Pier 3", "Pier 8", "Pier 14", "Pier 21", "Pier 25", "Pier 33", "Pier 40", "Pier 47", "Pier 52", "Pier 58"],
        "sources": ["the harbourmaster's log", "the mooring app", "Capt. Vasko", "the dock camera", "a fisherman", "the tide chart notes"],
    },
    "library": {
        "question": "Which shelf was the returned atlas filed on?",
        "options": [f"Shelf {x}" for x in ("7A", "9C", "12B", "15D", "18A", "21E", "24C", "27B", "30F", "33D")],
        "sources": ["the catalogue system", "the returns trolley note", "the night librarian", "the scan record", "a volunteer", "the shelving report"],
    },
}


def skins_for(fresh: bool) -> dict:
    return FRESH_SKINS if fresh else TRAIN_SKINS
