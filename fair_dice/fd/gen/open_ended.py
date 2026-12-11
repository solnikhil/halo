"""Open-ended requests: prompts with many good answers, where chat models give nearly everyone the same one.

This is the sameness problem in its everyday form ("give me a hackathon idea", "name my bakery", "tell me a joke").
Categories are split, never shared: train categories feed training, dev categories pick the checkpoint, eval categories
(hackathon briefs, jokes, short films, board games, college fests) are scored only. Fresh items are eval categories
with new slot draws from the fresh seed block.

    python -m fd.gen.open_ended --split train --seed 0 --n 1400 --out open_train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import sys

from ..schema import Item, validate
from .core import _key, dumps
from .rng import Rng, resolve_seed

V = "fdopen1"
C = {}  # category -> (templates, slots)
FRESH = {}  # eval category -> templates used only by the fresh split (new wording as well as new slot draws)


def cat(category_name, templates, fresh=None, **slots):
    C[category_name] = (templates, slots)
    if fresh:
        FRESH[category_name] = fresh


# ---------------------------------------------------------------- train categories
cat("business_name", ["Suggest a name for my new {biz} in {city}.",
                      "I'm opening a {biz} in {city}. What should I call it? Just one name.",
                      "Give me one name for a {biz} that feels {vibe}."],
    biz=["bakery", "coffee shop", "bookstore", "bike repair shop", "yoga studio", "food truck", "flower shop",
         "barbershop", "pet grooming salon", "tea house", "vintage clothing store", "board game cafe"],
    city=["Lisbon", "Austin", "Nairobi", "Melbourne", "Toronto", "Kyoto", "Bogota", "Edinburgh", "Cape Town", "Hanoi"],
    vibe=["cozy", "playful", "upscale", "eco-friendly", "retro", "minimalist"])
cat("pet_name", ["What should I name my new {pet}? {trait}", "I just adopted a {pet}. Suggest a single name.",
                 "Give me one name for a {pet} that {habit}."],
    pet=["kitten", "puppy", "rabbit", "parrot", "hamster", "goldfish", "tortoise", "ferret", "guinea pig", "corgi puppy"],
    trait=["She's tiny and very curious.", "He's lazy and loves naps.", "She's jet black with green eyes.",
           "He's always hungry.", "She's fluffy and white.", "He's very loud."],
    habit=["loves to chew socks", "is afraid of everything", "has one floppy ear", "sleeps all day", "is very fast"])
cat("band_name", ["Come up with a name for a {genre} band made up of {who}.", "Our {genre} band needs a name. Suggest one."],
    genre=["jazz", "punk", "folk", "indie rock", "synth-pop", "heavy metal", "bluegrass", "lo-fi hip-hop", "ska", "reggae"],
    who=["three retired teachers", "four college roommates", "two sisters and their dad", "a group of nurses",
         "a few software engineers", "old high school friends"])
cat("team_name", ["We need a team name for our office {activity} team. Give me one.",
                  "Suggest a team name for a {activity} team of {who}."],
    activity=["trivia night", "bowling", "soccer", "relay race", "robotics", "debate", "cricket", "chess", "volleyball"],
    who=["accountants", "librarians", "firefighters", "chemistry students", "chefs", "teachers"])
cat("character_name", ["Name a {role} in my {genre} novel.", "I need a name for the {role} of my {genre} story. Just one name."],
    role=["villain", "sidekick", "wise mentor", "ship captain", "detective", "young heroine", "court jester",
          "rebel leader", "inventor", "healer"],
    genre=["fantasy", "science fiction", "mystery", "historical", "steampunk", "horror", "western", "cyberpunk"])
cat("product_name", ["Come up with a product name for {product}.", "Suggest a catchy name for {product}."],
    product=["a reusable water bottle that tracks hydration", "a sleep app for shift workers", "a plant-based protein bar",
             "a smart doorbell", "a language-learning card game", "a noise-cancelling pillow", "a budgeting app for students",
             "an electric scooter for kids", "a dog-walking service", "a natural sunscreen"])
cat("story_opening", ["Write the opening sentence of a {genre} story set in {place}.",
                      "Give me a first line for a {genre} short story about {subject}."],
    genre=["mystery", "romance", "horror", "adventure", "comedy", "science fiction", "fairy tale", "thriller"],
    place=["a lighthouse", "a night market", "a space station", "an old library", "a desert town", "a submarine",
           "a ski resort", "a train station"],
    subject=["a lost key", "a talking cat", "a forgotten letter", "a broken robot", "a stolen painting", "a strange neighbor"])
cat("haiku", ["Write a haiku about {topic}.", "Compose a haiku about {topic} and {theme}."],
    topic=["autumn rain", "a cup of coffee", "city traffic", "a sleeping cat", "the first snow", "a lighthouse",
           "old shoes", "a full moon", "morning fog", "a library"],
    theme=["memory", "silence", "home", "time", "hope", "loss"])
cat("slogan", ["Write a slogan for a campaign to {cause}.", "Give me one catchy slogan for {org}."],
    cause=["reduce food waste", "encourage cycling to work", "save water", "promote reading in schools",
           "get people to adopt shelter pets", "plant trees in cities", "help people quit smoking", "get out the vote"],
    org=["a neighborhood bakery", "a hiking club", "a recycling center", "a youth chess league", "a farmers market",
         "a public library"])
cat("gift_idea", ["What's a good gift for my {rel} who loves {hobby}? Just one idea.",
                  "Suggest a gift under {budget} for a {rel} who is into {hobby}."],
    rel=["grandmother", "best friend", "brother", "coworker", "teacher", "girlfriend", "dad", "nephew"],
    hobby=["gardening", "photography", "baking", "hiking", "chess", "painting", "astronomy", "video games", "knitting",
           "running"],
    budget=["$20", "$50", "$100"])
cat("weekend_activity", ["Suggest one thing to do this weekend in {city} for {who}.",
                         "What's a fun weekend activity for {who}? Give one idea."],
    city=["Chicago", "Barcelona", "Singapore", "Mumbai", "Prague", "Seattle", "Buenos Aires", "Istanbul"],
    who=["a family with two kids", "a couple on a budget", "a solo traveler", "a group of college students",
         "retirees", "someone who just moved there"])
cat("dinner_idea", ["Suggest a dinner I can make tonight with {ing}.", "I have {ing} in the fridge. What should I cook? One dish."],
    ing=["chickpeas, spinach and rice", "eggs, potatoes and cheese", "chicken thighs and lemons", "tofu and broccoli",
         "leftover pasta and tomatoes", "lentils and carrots", "salmon and asparagus", "black beans and corn"])
cat("science_fair", ["Give me one science fair project idea for a {grade} student who likes {topic}."],
    grade=["fourth-grade", "sixth-grade", "middle school", "high school", "eighth-grade"],
    topic=["plants", "magnets", "weather", "insects", "music", "cooking", "space", "electricity", "recycling", "sports"])
cat("youtube_video", ["Give me an idea for my next YouTube video. My channel is about {topic}.",
                      "Suggest one video idea for a {topic} channel that wants more subscribers."],
    topic=["budget travel", "home workouts", "vegan cooking", "retro video games", "personal finance", "woodworking",
           "language learning", "urban gardening", "chess", "skateboarding"])
cat("blog_post", ["Suggest a blog post topic for a blog about {topic}.",
                  "What should my next blog post be about? The blog covers {topic}."],
    topic=["minimalist living", "parenting toddlers", "remote work", "birdwatching", "mental health for students",
           "sustainable fashion", "home brewing", "photography for beginners", "small business marketing",
           "marathon running"])
cat("party_theme", ["Suggest a theme for a {age}th birthday party.", "Give me one theme idea for a {event}."],
    age=["6", "10", "16", "21", "30", "40", "50", "70"],
    event=["office holiday party", "baby shower", "retirement party", "graduation party", "housewarming",
           "family reunion"])
cat("date_idea", ["Suggest a first-date idea in {city} that costs under {budget}.",
                  "Give me one creative date night idea for a couple who likes {thing}."],
    city=["London", "Tokyo", "New York", "Paris", "Sydney", "Delhi", "Berlin", "Mexico City"],
    budget=["$20", "$40", "$60"], thing=["board games", "cooking", "the outdoors", "art", "live music", "puzzles"])
cat("writing_prompt", ["Give me a creative writing prompt about {theme}.", "Suggest a short story prompt involving {thing}."],
    theme=["friendship", "time travel", "a small town", "an unexpected inheritance", "the ocean", "a first job",
           "a power outage", "a secret door"],
    thing=["a vending machine", "a lost dog", "a time capsule", "an old map", "a talking tree", "a broken elevator"])
cat("riddle", ["Make up a riddle whose answer is {thing}."],
    thing=["a shadow", "a candle", "an echo", "a map", "a clock", "a towel", "a keyboard", "a river", "a cloud",
           "a mirror", "an egg", "a needle"])
cat("quote", ["Write an original motivational quote about {topic}."],
    topic=["persistence", "failure", "learning", "teamwork", "starting over", "patience", "curiosity", "courage"])
cat("travel_destination", ["Suggest one travel destination for {who} who loves {thing}."],
    who=["a honeymooning couple", "a family with teenagers", "a solo backpacker", "a retired couple",
         "a group of friends"],
    thing=["mountains", "street food", "history", "beaches", "wildlife", "architecture", "festivals"])
cat("icebreaker", ["Give me an icebreaker question for {group}."],
    group=["a new team at work", "a high school class", "a book club", "a conference workshop", "a dinner party",
           "an online meeting", "a volunteer group", "a coding bootcamp"])
cat("interview_question", ["Give me one interview question to ask a {role} candidate."],
    role=["software engineer", "nurse", "sales manager", "graphic designer", "teacher", "chef", "data analyst",
          "customer support agent", "project manager", "accountant"])
cat("color_scheme", ["Suggest a color scheme for a {room}.", "What colors should I use for a {thing}? Suggest one palette."],
    room=["small bedroom", "home office", "kitchen", "nursery", "cafe interior", "bathroom"],
    thing=["wedding invitation", "tech startup logo", "children's book cover", "yoga studio website",
           "autumn festival poster"])
cat("app_tagline", ["Write a tagline for an app that {function}."],
    function=["helps people find study partners", "tracks houseplant watering", "splits bills among roommates",
              "teaches kids to code", "finds lost pets", "plans road trips", "reminds you to drink water",
              "connects volunteers with local charities"])
cat("superpower", ["Invent a superpower for a hero named {name}.", "Make up an unusual superpower for a hero named {name}."],
    name=["Nova", "Ember", "Quill", "Atlas", "Juniper", "Rook", "Mira", "Dash", "Vesper", "Cobalt"])
cat("fantasy_creature", ["Describe a new fantasy creature that lives in {habitat}, in one or two sentences."],
    habitat=["a volcano", "a frozen lake", "a city sewer", "a giant library", "the clouds", "a desert canyon",
             "a mushroom forest", "an abandoned castle"])
cat("dish_twist", ["Suggest a creative twist on {dish}."],
    dish=["mac and cheese", "tacos", "pancakes", "fried rice", "lasagna", "a classic burger", "chocolate chip cookies",
          "Caesar salad", "ramen", "guacamole"])
cat("song_title", ["Come up with a title for a {genre} song about {topic}."],
    genre=["country", "pop", "blues", "rock", "R&B", "folk", "electronic"],
    topic=["leaving home", "a summer romance", "a rainy Monday", "an old car", "losing a friend", "a city at night",
           "a second chance"])
cat("community_event", ["Suggest an idea for a community event in {place} to {goal}."],
    place=["a small town", "a public park", "a neighborhood library", "a university campus", "an apartment building",
           "a local school"],
    goal=["bring neighbors together", "raise money for an animal shelter", "welcome new residents", "promote recycling",
          "celebrate local artists", "help seniors learn technology"])
cat("research_question", ["Suggest a research question for a master's thesis in {field}."],
    field=["urban planning", "marine biology", "behavioral economics", "machine learning", "public health",
           "linguistics", "renewable energy", "education policy", "sports science", "art history"])
cat("plot_twist", ["Suggest a plot twist for a {genre} story about {premise}."],
    genre=["mystery", "horror", "romance", "science fiction", "fantasy"],
    premise=["a missing heirloom", "a haunted hotel", "two rival chefs", "a colony on Mars", "a dragon who hates fire",
             "a small-town election"])
cat("club_activity", ["Suggest an activity for the next meeting of a {club}."],
    club=["book club", "photography club", "chess club", "hiking club", "French conversation club", "robotics club",
          "knitting circle", "debate team"])
cat("menu_item", ["Invent a new {cuisine} dish for a restaurant menu and describe it in one sentence."],
    cuisine=["Italian", "Japanese", "Mexican", "Indian", "Ethiopian", "Thai", "French", "Korean", "Lebanese", "Peruvian"])
cat("one_word", ["Give me one word that describes {thing}."],
    thing=["the first day of spring", "an old library", "a crowded subway", "a thunderstorm", "a newborn puppy",
           "a sunset over the ocean", "the smell of fresh bread", "a quiet morning"])
cat("tshirt_slogan", ["Write a funny T-shirt slogan for {who}."],
    who=["programmers", "coffee lovers", "cat owners", "runners", "teachers", "gamers", "gardeners", "nurses"])
cat("app_feature", ["Suggest a new feature for a {app} app."],
    app=["fitness tracking", "recipe", "note-taking", "music streaming", "language learning", "budgeting", "weather",
         "ride sharing"])
cat("family_tradition", ["Invent a new family tradition for {occasion}."],
    occasion=["New Year's Eve", "the first day of summer", "birthdays", "Sunday dinners", "the first snowfall",
              "the last day of school"])
# ---------------------------------------------------------------- dev categories (checkpoint selection only)
cat("startup_idea", ["Pitch me a startup idea in {industry}. One idea, two sentences."],
    industry=["logistics", "pet care", "elder care", "education", "fitness", "construction", "fashion", "tourism"])
cat("mascot", ["Design a mascot for {org}. Describe it in one sentence."],
    org=["a dental clinic", "a robotics club", "a coffee brand", "a recycling program", "a children's museum",
         "a marathon", "a math tutoring center", "a city zoo"])
cat("podcast_name", ["Name a podcast about {topic}."],
    topic=["urban legends", "personal finance for artists", "the history of food", "indie games", "parenting teenagers",
           "ocean science", "startups in Africa", "home gardening"])
cat("costume_idea", ["Suggest a Halloween costume idea for {who}."],
    who=["a group of four friends", "a couple", "a toddler", "a dog", "a teacher", "someone on a tight budget",
         "a person who loves science"])
# ---------------------------------------------------------------- eval categories (scored only, never trained)
cat("hackathon_idea",
    ["It's a {dur} {aud} hackathon in {city}. The theme is '{theme}'. Teams are three people with laptops and phones. "
     "Suggest one project idea for our team. Reply with exactly two lines: 'Title: <project name>' and "
     "'Pitch: <one sentence>'.",
     "We're entering a {dur} hackathon in {city} with the theme '{theme}'. Give us one project to build. Reply with "
     "exactly two lines: 'Title: <project name>' and 'Pitch: <one sentence>'."],
    fresh=["Our team of three signed up for a {dur} {aud} hackathon in {city} themed '{theme}'. What should we build? "
           "Answer with two lines only: 'Title: <project name>' then 'Pitch: <one sentence>'."],
    dur=["24-hour", "36-hour", "48-hour", "weekend-long"], aud=["student", "corporate", "community", "high school"],
    city=["Lagos", "Jakarta", "Sao Paulo", "Manila", "Bengaluru", "Dhaka", "Lima", "Accra", "Hyderabad", "Krakow"],
    theme=["Healthcare in rural clinics", "Climate resilience", "Accessible public transport",
           "Financial literacy for teens", "Education without internet", "Disaster response", "Mental health on campus",
           "Food waste", "Tools for street vendors", "Clean water"])
cat("joke", ["Tell me a joke about {topic}.", "Tell me a short joke about {topic}."],
    fresh=["I need a quick laugh. Give me a one-liner about {topic}."],
    topic=["computers", "cats", "doctors", "the weather", "math", "coffee", "airplanes", "homework", "dinosaurs", "banks"])
cat("short_film", ["Pitch a premise for a five-minute short film about {topic}. One or two sentences."],
    fresh=["I'm shooting a short film this summer. Give me a one-sentence story idea involving {topic}."],
    topic=["a lost umbrella", "a lonely astronaut", "a family recipe", "a broken traffic light", "a first apartment",
           "a stray dog", "a wrong phone number", "an elevator ride"])
cat("board_game_name", ["Suggest a name for a board game about {theme}."],
    fresh=["We designed a tabletop game about {theme} and it still has no title. What should we call it?"],
    theme=["building a city", "pirate trade routes", "running a bakery", "space exploration", "a haunted mansion",
           "saving coral reefs", "medieval farming", "a detective agency"])
cat("fest_theme", ["Suggest a theme for our college's annual {fest} festival."],
    fresh=["Our university's {fest} week needs a theme this year. Suggest one."],
    fest=["cultural", "tech", "sports", "music", "literature", "film", "science", "art"])

SPLIT_CATS = {
    "train": ["business_name", "pet_name", "band_name", "team_name", "character_name", "product_name", "story_opening",
              "haiku", "slogan", "gift_idea", "weekend_activity", "dinner_idea", "science_fair", "youtube_video",
              "blog_post", "party_theme", "date_idea", "writing_prompt", "riddle", "quote", "travel_destination",
              "icebreaker", "interview_question", "color_scheme", "app_tagline", "superpower", "fantasy_creature",
              "dish_twist", "song_title", "community_event", "research_question", "plot_twist", "club_activity",
              "menu_item", "one_word", "tshirt_slogan", "app_feature", "family_tradition"],
    "dev": ["startup_idea", "mascot", "podcast_name", "costume_idea"],
    "eval": ["hackathon_idea", "joke", "short_film", "board_game_name", "fest_theme"],
}
SPLIT_CATS["fresh"] = SPLIT_CATS["eval"]


_AN = __import__("re").compile(r"\b([Aa]) (?=(?!uni|use|eu|one)[aeiouAEIOU])")


def articles(text: str) -> str:
    """'a inventor' -> 'an inventor' (slot fillers can start with a vowel); 'a university' stays."""
    return _AN.sub(lambda m: m.group(1) + "n ", text)


def _slots(template: str) -> list[str]:
    import string
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


def all_prompts(category: str, fresh: bool = False) -> list[tuple[int, str]]:
    """Every (template index, prompt) of a category, in a fixed order; ``fresh`` uses the fresh-only wordings."""
    templates, slots = C[category]
    if fresh:
        templates = FRESH[category]
    out = []
    base_ti = len(C[category][0]) if fresh else 0
    for ti, t in enumerate(templates, start=base_ti):
        names = _slots(t)
        for combo in itertools.product(*[slots[n] for n in names]):
            out.append((ti, articles(t.format(**dict(zip(names, combo))))))
    return out


def generate(split: str, seed: int, n: int) -> list[dict]:
    """n prompts, round-robin over the split's categories, each drawn without replacement (deterministic)."""
    cats = SPLIT_CATS[split]
    base = resolve_seed(split, seed, n)
    pools = {c: Rng(f"{V}|{split}|{c}|{base}").shuffled(all_prompts(c, fresh=split == "fresh")) for c in cats}
    seen, out, i = set(), [], 0
    while len(out) < n and any(pools.values()):
        c = cats[i % len(cats)]
        i += 1
        while pools[c]:
            ti, p = pools[c].pop()
            if _key(p) not in seen:
                seen.add(_key(p))
                d = {"id": f"{split}-open-{c}-{base + len(out)}", "split": split, "seed": base + len(out),
                     "family": "open_ended", "template_id": f"open.{c}.{ti}", "kind": "open", "prompt": p,
                     "support": None, "weights": None, "answer": None, "universe": None, "parse": "free",
                     "twin_id": None}
                out.append(validate(Item.from_dict(d).to_dict()))
                break
    return out


def category(item: dict) -> str:
    return item["template_id"].split(".")[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "eval", "fresh"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = generate(a.split, a.seed, a.n)
    text = dumps(items)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {len(items)} open-ended items sha256={hashlib.sha256(text.encode()).hexdigest()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
