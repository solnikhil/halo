"""Fixed word lists. Train and held-out pools are disjoint by design (see ``fd/gen/README.md``).

Finite universes have a uniform target over the listed items. ``ordered`` universes have a fixed natural order (used for
"the X that comes right after Y" twins); unordered ones use alphabetical order for twins. ``first_ok`` is False where "the
first X" is ambiguous (week start, zodiac start, compass start)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Universe:
    key: str
    cat: str  # singular noun phrase: "a random {cat}"
    items: tuple[str, ...]
    ordered: bool
    order_desc: str = ""  # appended to order-based twins, e.g. "in order from the Sun"
    first_ok: bool = True


# ---- finite universes used in TRAIN only
TRAIN_UNIVERSES = (
    Universe("continents", "continent",
             ("Africa", "Antarctica", "Asia", "Australia", "Europe", "North America", "South America"), False),
    Universe("oceans", "ocean", ("Arctic", "Atlantic", "Indian", "Pacific", "Southern"), False),
    Universe("rainbow", "color of the rainbow",
             ("red", "orange", "yellow", "green", "blue", "indigo", "violet"), True, "in rainbow order"),
    Universe("greek", "Greek letter",
             ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
              "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"),
             True, "in the Greek alphabet"),
    Universe("compass", "compass direction",
             ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"),
             True, "going clockwise", first_ok=False),
    Universe("noble_gases", "noble gas", ("helium", "neon", "argon", "krypton", "xenon", "radon"),
             True, "by atomic number"),
    Universe("c_major", "note of the C major scale", ("C", "D", "E", "F", "G", "A", "B"), True, "going up the scale"),
)

# ---- finite universes used in DEV / EVAL / FRESH only (never in train)
US_STATES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland",
    "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming",
)
HELD_UNIVERSES = (
    Universe("us_states", "US state", US_STATES, False),
    Universe("months", "month of the year",
             ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"), True, "in the calendar"),
    Universe("planets", "planet of the solar system",
             ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"), True,
             "in order from the Sun"),
    # Common spellings; ICAO writes Alfa, Juliett and Xray. The eval parser should accept those aliases.
    Universe("nato", "NATO phonetic alphabet code word",
             ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima",
              "Mike", "November", "Oscar", "Papa", "Quebec", "Romeo", "Sierra", "Tango", "Uniform", "Victor", "Whiskey",
              "X-ray", "Yankee", "Zulu"), True, "in the alphabet"),
    Universe("chess", "chess piece", ("bishop", "king", "knight", "pawn", "queen", "rook"), False),
    Universe("zodiac", "zodiac sign",
             ("Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn",
              "Aquarius", "Pisces"), True, "in the usual zodiac order", first_ok=False),
    Universe("weekdays", "day of the week",
             ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"), True, "in the week",
             first_ok=False),
    Universe("elements20", "chemical element among the first twenty",
             ("hydrogen", "helium", "lithium", "beryllium", "boron", "carbon", "nitrogen", "oxygen", "fluorine", "neon",
              "sodium", "magnesium", "aluminum", "silicon", "phosphorus", "sulfur", "chlorine", "argon", "potassium",
              "calcium"), True, "by atomic number"),
)

# ---- canonical only: "a random letter"
ALPHABET = Universe("alphabet", "letter of the English alphabet", tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), True,
                    "in the alphabet")

# ---- open universes. Train categories carry a pool that the SFT builder samples targets from (uniformly); held-out
# categories carry no pool (eval reports coverage and top-1 share only).
OPEN_TRAIN = {
    "fruit": ("apple", "banana", "cherry", "mango", "pear", "peach", "plum", "kiwi", "grape", "orange", "lemon", "lime",
              "papaya", "guava", "apricot", "fig", "pineapple", "watermelon", "blueberry", "raspberry", "pomegranate",
              "coconut", "nectarine", "lychee"),
    "animal": ("tiger", "elephant", "giraffe", "zebra", "kangaroo", "otter", "penguin", "dolphin", "wolf", "fox", "owl",
               "rabbit", "koala", "panda", "camel", "moose", "beaver", "hedgehog", "octopus", "lion", "bear", "deer",
               "squirrel", "turtle"),
    "sport": ("soccer", "basketball", "tennis", "cricket", "rugby", "golf", "swimming", "volleyball", "baseball",
              "hockey", "badminton", "cycling", "rowing", "fencing", "archery", "boxing", "skiing", "surfing",
              "handball", "table tennis"),
    "musical instrument": ("piano", "violin", "guitar", "flute", "trumpet", "cello", "drums", "clarinet", "harp",
                           "saxophone", "oboe", "trombone", "banjo", "ukulele", "accordion", "harmonica", "viola",
                           "tuba", "mandolin", "xylophone"),
    "vegetable": ("carrot", "broccoli", "spinach", "potato", "onion", "pepper", "cucumber", "lettuce", "cabbage",
                  "celery", "zucchini", "eggplant", "pumpkin", "radish", "beet", "kale", "leek", "pea", "corn",
                  "cauliflower"),
}
OPEN_HELD = ("first name", "city", "dog breed", "flower", "board game", "dessert")

# ---- word pools for user-given lists (list_pick, shuffle). Train and held pools are disjoint.
LIST_POOLS_TRAIN = {
    "food": ("pizza", "tacos", "sushi", "curry", "ramen", "salad", "burgers", "pasta", "dumplings", "falafel"),
    "activity": ("hiking", "reading", "swimming", "cooking", "painting", "cycling", "gardening", "yoga", "chess", "baking"),
    "genre": ("comedy", "horror", "drama", "thriller", "romance", "documentary", "western", "musical", "fantasy"),
    "drink": ("coffee", "tea", "juice", "soda", "water", "milk", "lemonade", "smoothie", "cocoa"),
}
LIST_POOLS_HELD = {
    "suit": ("hearts", "diamonds", "clubs", "spades"),
    "game": ("checkers", "Monopoly", "Scrabble", "Risk", "Clue", "Catan", "Go", "Uno"),
    "sweet": ("cake", "pie", "ice cream", "cookies", "brownies", "pudding", "cheesecake", "tiramisu"),
    "place": ("Paris", "Tokyo", "Rome", "Cairo", "Lima", "Oslo", "Seoul", "Lisbon"),
    "pet": ("dog", "cat", "hamster", "parrot", "goldfish", "lizard", "rabbit", "ferret"),
}
