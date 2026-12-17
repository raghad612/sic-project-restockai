"""Rule-based parser: the safety net when no LLM is available or the LLM reading is not usable.

It produces the same RAW dictionary as the LLM (see schema.py) and is checked by the same
validate_raw(). It understands short, common phrasings only; anything else becomes "unclear".
"""
import re

from src.whatif.schema import family_key

# words that point to scenarios outside Level 1 (forecast, price and promotion changes)
UNSUPPORTED_PATTERNS = [
    (r"\b(price|prices|pricing|discount\w*|cheaper|expensive|promo|promos|promotion\w*|on sale)\b",
     "Price, discount and promotion scenarios are not supported."),
    (r"\b(demand|sales|forecast\w*)\b(?!\s+estimate)(?:\s+\w+){0,3}?\s+(double\w*|tripl\w*|increas\w*|decreas\w*|drop\w*|go(es)?\s+up|go(es)?\s+down|"
     r"ris\w*|fall\w*|grow\w*|change\w*|spike\w*)",
     "Changing the demand forecast is not supported: forecasts stay fixed."),
    (r"\b(double|triple|increase|raise|decrease|reduce|change|lower\s+the)\s+(the\s+)?(demand|forecast\w*|q10|q50|q90)\b",
     "Changing the demand forecast is not supported: forecasts stay fixed."),
    (r"\b(retrain\w*|new model|weather|holiday\w*|competitor\w*)\b",
     "Only stock and ordering-basis changes can be simulated."),
]

# The 33 product families of the Corporacion Favorita dataset (items.csv). Our subset uses 15 of them.
# Checked against items_v1.parquet in notebook 12 (section 2b).
FAVORITA_FAMILIES = (
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BEVERAGES", "BOOKS", "BREAD/BAKERY", "CELEBRATION", "CLEANING",
    "DAIRY", "DELI", "EGGS", "FROZEN FOODS", "GROCERY I", "GROCERY II", "HARDWARE", "HOME AND KITCHEN I",
    "HOME AND KITCHEN II", "HOME APPLIANCES", "HOME CARE", "LADIESWEAR", "LAWN AND GARDEN", "LINGERIE",
    "LIQUOR,WINE,BEER", "MAGAZINES", "MEATS", "PERSONAL CARE", "PET SUPPLIES", "PLAYERS AND ELECTRONICS",
    "POULTRY", "PREPARED FOODS", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES", "SEAFOOD",
)
NAME_STOPWORDS = {"and", "i", "ii"}

# Everyday words -> the Favorita families they can mean. One family: used (with a note).
# Several families: the app asks which one, it never picks. Reviewed with Raghad's PR #52 comments:
# "grocery" (GROCERY I or II), "cleaner"/"detergent"/"soap" (CLEANING or HOME CARE) and
# "cheese" (DAIRY or DELI) are ambiguous on purpose.
SYNONYMS = {
    "egg": ("EGGS",),
    "milk": ("DAIRY",), "yogurt": ("DAIRY",), "yoghurt": ("DAIRY",), "butter": ("DAIRY",),
    "cheese": ("DAIRY", "DELI"),
    "bread": ("BREAD/BAKERY",), "bakery": ("BREAD/BAKERY",),
    "chicken": ("POULTRY",), "beef": ("MEATS",),
    "fruit": ("PRODUCE",), "vegetable": ("PRODUCE",), "veg": ("PRODUCE",),
    "juice": ("BEVERAGES",), "soda": ("BEVERAGES",), "water": ("BEVERAGES",),
    "drink": ("BEVERAGES", "LIQUOR,WINE,BEER"),
    "fish": ("SEAFOOD",),
    "alcohol": ("LIQUOR,WINE,BEER",),
    "detergent": ("CLEANING", "HOME CARE"), "cleaner": ("CLEANING", "HOME CARE"),
    "soap": ("CLEANING", "HOME CARE", "PERSONAL CARE"),
    "shampoo": ("PERSONAL CARE", "BEAUTY"), "toothpaste": ("PERSONAL CARE",),
    "meal": ("PREPARED FOODS",),
}


def name_index():
    """word (singular) -> families whose name contains it, over the whole Favorita taxonomy."""
    index = {}
    for fam in FAVORITA_FAMILIES:
        for part in re.split(r"[ /,]+", fam.lower()):
            if part and part not in NAME_STOPWORDS:
                index.setdefault(singular(part), set()).add(fam)
    return index


ZERO_PATTERNS = [
    r"\bzero\s+(stock|inventory|units)\b", r"\bno\s+(stock|inventory)\b", r"\bout of stock\b",
    r"\b(empty|nothing in stock|nothing on hand)\b", r"\bwith\s+zero\b", r"\bwith\s+0\b",
    r"\bstock\s+(is\s+|of\s+)?(zero|0)\b", r"\b(zero|0)\s+(stock|units)\b",
]

LEVEL_WORDS = {
    "low": r"\b(low|lower|lowest|minimum|q10|pessimistic)\b",
    "expected": r"\b(expected|middle|median|average|central|q50|normal)\b",
    "high": r"\b(high|higher|highest|maximum|upper|q90|safe|safer)\b",
}
POLICY_WORDS = r"\b(policy|policies|strategy|strategies|basis|estimate|rule|rules)\b"

# Product groups for an ordering-basis change (shared with the LLM grounding in interpret.py).
# "all" or "every" alone does NOT mean both groups ("all perishable products" = perishables only);
# only explicit whole-store expressions do (Raghad, PR #52 review 2).
PERISHABLE_WORDS = r"\b(perishables?|fresh goods|fresh products|fresh food|fresh items|fresh)\b"
NONPERISHABLE_WORDS = r"\b(non[\s-]?perishables?|other products|everything else|dry goods|shelf[\s-]stable)\b"
WHOLE_STORE_WORDS = (r"\b(all products|all (?:the )?items|all product groups|all groups|every product|every item|"
                     r"everything(?!\s+else)|whole store|entire store|both groups|both product groups)\b")

NUMBER = r"(\d+(?:\.\d+)?)"

ONES = {"zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
        "ninety": 90}


def words_to_digits(text):
    """'thirty eggs' -> '30 eggs', 'twenty-five' -> '25', 'a hundred' -> '100'. Lower-case text only.
    'zero' stays a word (the zero-stock phrases look for it); 'one' is not converted ("which one")."""
    def tens_ones(match):
        return str(TENS[match.group(1)] + ONES.get(match.group(2) or "", 0))
    ones = "|".join(k for k in ONES if k != "zero")
    text = re.sub(r"\b(" + "|".join(TENS) + r")(?:[\s-](" + ones + r"))?\b", tens_ones, text)
    text = re.sub(r"\b(?:a|one)\s+hundred\b", "100", text)
    text = re.sub(r"(?<!couple )(?<!few )\ba\s+dozen\b", "12", text)   # "a couple dozen" stays vague
    text = re.sub(r"\b(" + ones + r")\b", lambda m: str(ONES[m.group(1)]), text)
    return text


def words(text):
    return re.findall(r"[a-z]+", text)


def singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def find_item(text, item_ids):
    """An item number named in the question, or None. 'item 103665' or a bare number that is an item."""
    match = re.search(r"\bitem\s*(?:number|no\.?|nbr|#)?\s*#?\s*(\d+)\b", text)
    if match:
        return int(match.group(1))
    for number in re.findall(r"\b\d{4,}\b", text):
        if int(number) in item_ids:
            return int(number)
    return None


def find_family(text, families=None):
    """Product group named in the question: (family, note, candidates, word).
    - family: one family, or None;
    - note: shown to the user when an everyday word was mapped ("milk" -> DAIRY);
    - candidates / word: when the words could mean several families, the possible families and the
      word, so the app can ask instead of guessing.
    Matching uses the whole Favorita taxonomy; whether the family is in this store/date is checked later.
    `families` (the slice's families) is accepted for compatibility and is not needed."""
    sure, unsure = {}, []           # sure: family -> (word, via synonym); unsure: (word, candidates)
    # 1. full family names typed as is ("bread/bakery", "grocery i", "home care")
    for fam in FAVORITA_FAMILIES:
        if re.search(r"(?<![a-z])" + re.escape(fam.lower()) + r"(?![a-z])", text):
            sure[fam] = (fam.lower(), False)
    # 2. single words: part of a family name, or an everyday word. A word that fits several
    #    families only counts when no family is named for sure ("frozen foods": FROZEN FOODS).
    index = name_index()
    for word in words(text):
        base = singular(word)
        options = set(index.get(base, set())) | set(SYNONYMS.get(base, ()))
        if not options:
            continue
        if len(options) == 1:
            fam = options.pop()
            sure.setdefault(fam, (word, base not in index))
        else:
            unsure.append((word, sorted(options)))
    if len(sure) == 1:
        fam, (word, via_synonym) = next(iter(sure.items()))
        note = f"Interpreted '{word}' as the product group {fam}." if via_synonym else None
        return fam, note, [], None
    if len(sure) > 1:
        return None, None, sorted(sure), "/".join(w for w, _ in sure.values())
    if unsure:
        word, options = unsure[0]
        return None, None, options, word
    return None, None, [], None


def numbers_without(text, exclude):
    """Numbers in the text, except the item number."""
    out = []
    for n in re.findall(NUMBER, text):
        if exclude is not None and n == str(exclude):
            continue
        out.append(float(n))
    return out


def parse_policy(text):
    """policy_change dict, "unclear", or None if the question is not about the ordering basis."""
    has_policy_word = re.search(POLICY_WORDS, text) is not None
    levels = [lvl for lvl, pat in LEVEL_WORDS.items() if re.search(pat, text)]
    action_words = r"\b(order|ordering|use|using|based on|switch\w*|change\w*|move|go)\b"
    if not has_policy_word and not (levels and re.search(action_words, text)):
        return None
    if len(levels) != 1:
        # "change from expected to high": take the level after "to"
        to_match = re.search(r"\bto\s+(?:the\s+)?(\w+)", text)
        to_level = None
        if to_match:
            for lvl, pat in LEVEL_WORDS.items():
                if re.fullmatch(pat.replace(r"\b", ""), to_match.group(1)):
                    to_level = lvl
        if to_level is None:
            return "unclear"
        levels = [to_level]
    level = levels[0]

    non = re.search(NONPERISHABLE_WORDS, text)
    per = re.search(PERISHABLE_WORDS, re.sub(NONPERISHABLE_WORDS, " ", text))
    whole = re.search(WHOLE_STORE_WORDS, text)
    if (per and non) or (whole and not per and not non):
        return {"perishable": level, "nonperishable": level}  # both named, or the whole store
    if per:
        return {"perishable": level, "nonperishable": None}
    if non:
        return {"perishable": None, "nonperishable": level}
    return "no_group"                                         # ask: which products?


ASK_SET_OR_ADD = "ask_set_or_add"   # marks a stock change that could mean set N or add N


def parse_stock(text, orders):
    """stock_change dict, "unclear", or None if the question is not about stock."""
    item_ids = {int(i) for i in orders["item_nbr"]}
    item = find_item(text, item_ids)
    family, note, candidates, word = find_family(text)
    if item is None and candidates:
        return ("ambiguous", word, candidates), note
    is_zero = any(re.search(p, text) for p in ZERO_PATTERNS)
    stock_words = re.search(r"\b(stock|inventory|on hand|available|units|unit|kg|have|had|in store)\b", text)
    numbers = numbers_without(text, item)

    if not (stock_words or is_zero or (numbers and (item or family))):
        return None, note

    target = "item" if item is not None else ("family" if family else "all")
    base = {"target": target, "item_nbr": item, "family": family, "stated_current": None}

    from_to = re.search(r"\bfrom\s+" + NUMBER + r"\s*(?:units?|kg)?\s+to\s+" + NUMBER, text)
    if from_to:
        return {**base, "action": "set", "amount": float(from_to.group(2)),
                "stated_current": float(from_to.group(1))}, note

    add = re.search(r"\b(?:add|plus|extra|another|increase\w*\s+(?:\w+\s+){0,4}by|receive\w*|get)\s+" + NUMBER, text) \
        or re.search(NUMBER + r"\s*(?:units?|kg)?\s+more\b", text)
    remove = re.search(r"\b(?:remove|lose|lost|minus|decrease\w*\s+(?:\w+\s+){0,4}by|reduce\w*\s+(?:\w+\s+){0,4}by|"
                       r"sell\w*|spoil\w*|throw\w*\s+away)\s+" + NUMBER, text) \
        or re.search(NUMBER + r"\s*(?:units?|kg)?\s+(?:fewer|less)\b", text)
    to_value = re.search(r"\b(?:to|have|had|with|of|at|is|be|start\w*\s+with)\s+" + NUMBER, text) \
        or re.search(NUMBER + r"\s*(?:units?|kg)?\s+(?:available|on hand|in stock|left)\b", text)

    # "had 12 in stock" can mean "the stock is 12" (set) or "12 more" (add). Unless the wording
    # says which, the scenario is marked and the user is asked after the product checks
    # (Raghad, PR #52 review 2: never pick one of two readings silently).
    explicit_set = re.search(r"\bto\s+" + NUMBER, text) or re.search(
        r"\b(already|only|exactly|in total|total of|currently|still|now|just)\b|\b(?:is|be|at)\s+" + NUMBER, text)

    if remove and not to_value:
        return {**base, "action": "remove", "amount": float(remove.group(1))}, note
    if add and not re.search(r"\bto\s+" + NUMBER, text):
        return {**base, "action": "add", "amount": float(add.group(1))}, note
    if to_value:
        amount = float(to_value.group(1))
    elif is_zero:
        amount = 0.0
    elif len(numbers) == 1:
        amount = numbers[0]
    else:
        return "unclear", note
    change = {**base, "action": "set", "amount": amount}
    if amount > 0 and not explicit_set:                   # 0 is never ambiguous: adding 0 changes nothing
        change[ASK_SET_OR_ADD] = True
    return change, note


def parse(question, orders):
    """Question -> (RAW dict, notes). notes are plain-English remarks to show as warnings."""
    text = " " + words_to_digits(str(question).lower().strip()) + " "
    text = text.replace("non perishable", "non-perishable")
    notes = []

    for pattern, reason in UNSUPPORTED_PATTERNS:
        if re.search(pattern, text):
            return {"intent": "unsupported", "stock_change": None, "policy_change": None,
                    "reason": reason}, notes

    policy = parse_policy(text)
    # a pure policy question can contain no stock: do not read "expected" numbers as stock
    stock, note = (None, None)
    if not (isinstance(policy, dict) and not re.search(r"\b(stock|inventory|units|on hand)\b", text)):
        stock, note = parse_stock(text, orders)
    if note:
        notes.append(note)

    if isinstance(stock, tuple) and stock[0] == "ambiguous":
        _, word, candidates = stock
        here = {family_key(f) for f in orders["family"].astype(str).unique()}
        listed = ", ".join(f + ("" if f in here else " (not in this store's list)") for f in candidates)
        return {"intent": "unclear", "stock_change": None, "policy_change": None,
                "reason": f"'{word}' could mean more than one product group: {listed}. "
                          "Which product group do you mean? You can also give an item number."}, notes
    if policy == "no_group":
        return {"intent": "unclear", "stock_change": None, "policy_change": None,
                "reason": "For which products: perishable products, other (non-perishable) products, "
                          "or all products?"}, notes
    if policy == "unclear" or stock == "unclear":
        reason = ("Which ordering basis do you want: low, expected or high demand estimate?"
                  if policy == "unclear" else "I could not tell what the new stock should be.")
        return {"intent": "unclear", "stock_change": None, "policy_change": None, "reason": reason}, notes
    if policy is None and stock is None:
        return {"intent": "unclear", "stock_change": None, "policy_change": None,
                "reason": "I could not find a stock or ordering-basis change in the question."}, notes
    return {"intent": "whatif", "stock_change": stock, "policy_change": policy, "reason": ""}, notes
