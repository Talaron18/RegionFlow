"""The 80 fresh prompts in both wordings (map_design.md section 7). Which one is used is decided by the prompt test
(MODERN_BASE_EVAL "Prompt wording"), before anything is generated.
  train : the sentence of bench/e1b_gen.py, as bench/prompt_test.py train_prompt
  e1    : worded as runs/e1/prompts.json "core" (sleeve, free pose words, background). "their" instead of his / her.
Sides are the person's own, read from the photos by Claude; M029 and M057 are mirror pictures: side as it appears.
"""
from prompt_test import CHEST, FWD, HIGH, LOW, RAISE

FREE = {CHEST: "bent up in front of the body", LOW: "held low beside the body", FWD: "reaching out", RAISE: "lifted beside "
        "the shoulders", HIGH: "lifted high overhead"}
L, R = "left", "right"
OBJ = {"bottle": "a green glass bottle", "mug": "a white mug", "book": "a closed red book", "microphone": "a black handheld "
       "microphone", "ball": "a red ball", "bouquet": "a bouquet of pink flowers", "trophy": "a silver trophy", "teacup":
       "a white teacup", "scroll": "a rolled white scroll", "camera": "a small black camera", "camera_front": "a small black "
       "camera", "helmet": "a white football helmet", "icecream": "an ice cream cone"}
# id: (side, pose, sleeve, background)
P = {
    "M001": (R, CHEST, "arm in a loose white shirt sleeve", "striped vest and black background"),
    "M003": (R, LOW, "arm in a short striped sleeve", "stubble field"),
    "M004": (L, CHEST, "bare arm", "white tank top"),
    "M010": (R, FWD, "arm in a short black sleeve", "green leaves"),
    "M011": (R, CHEST, "bare arm", "bare chest"),
    "M012": (R, LOW, "arm in a short grey uniform sleeve", "dark forest"),
    "M015": (L, FWD, "bare arm", "grey road"),
    "M016": (R, CHEST, "arm in a short red sleeve", "red T-shirt"),
    "M017": (L, CHEST, "arm in a short white sleeve", "white T-shirt"),
    "M018": (R, FWD, "bare arm", "white background"),
    "M020": (R, CHEST, "arm in a black jacket sleeve", "black jacket"),
    "M021": (L, CHEST, "arm in a white martial arts sleeve", "white uniform"),
    "M022": (R, RAISE, "bare arm", "green plants"),
    "M023": (R, RAISE, "bare arm", "grey asphalt"),
    "M024": (L, CHEST, "arm in a black sleeve with a silver watch on the wrist", "black shirt"),
    "M025": (L, LOW, "bare arm", "dark grey wall"),
    "M026": (L, CHEST, "arm in a light blue shirt sleeve", "light blue shirt"),
    "M028": (R, LOW, "arm in a short red sleeve", "workshop"),
    "M029": (L, LOW, "arm in a short black sleeve", "wooden lockers"),
    "M033": (L, CHEST, "bare arm", "bare chest"),
    "M036": (L, HIGH, "arm in a short blue sleeve", "tall green plants"),
    "M037": (R, FWD, "arm in a white martial arts sleeve", "bright training hall"),
    "M038": (R, LOW, "arm in a short white sleeve", "black stage"),
    "M040": (L, CHEST, "arm in a short red sleeve", "red T-shirt"),
    "M041": (R, CHEST, "arm in a black blouse sleeve", "black blouse"),
    "M045": (L, CHEST, "bare arm", "light blue tunic"),
    "M046": (L, RAISE, "bare arm with a tattoo", "cream blinds"),
    "M049": (R, CHEST, "arm in a short grey sleeve", "grey T-shirt"),
    "M051": (L, CHEST, "arm in a blue shirt sleeve", "blue shirt"),
    "M054": (L, CHEST, "arm in a yellow sleeve", "yellow and orange robes"),
    "M055": (L, FWD, "bare arm", "yellow wall"),
    "M057": (L, CHEST, "arm in a fluffy white sleeve", "fluffy white sweater"),
    "M058": (R, FWD, "arm in a short brown sleeve", "green forest"),
    "M060": (R, CHEST, "arm in a yellow sleeve", "yellow top and dark wall"),
    "M061": (R, CHEST, "arm in a short white sleeve with a blue glove", "white lab coat"),
    "M062": (L, FWD, "arm in a light blue sleeve", "grey house wall"),
    "M063": (L, LOW, "arm in a short grey sleeve", "sports field"),
    "M064": (R, CHEST, "arm in a short black sleeve", "black T-shirt"),
    "M065": (L, CHEST, "arm in a dark red jacket sleeve", "dark red jacket"),
    "M066": (L, CHEST, "arm in a white sweater sleeve", "white sweater"),
    "M067": (L, CHEST, "arm in a short turquoise sleeve", "turquoise T-shirt"),
    "M068": (R, LOW, "arm in a short striped sleeve", "projection screen"),
    "M069": (R, CHEST, "arm in a grey sleeve", "grey shirt"),
    "M070": (L, LOW, "arm in a black jacket sleeve", "black and white checked wall"),
    "M071": (L, FWD, "arm in a short white sleeve", "grey concrete"),
    "M072": (R, CHEST, "arm in a short blue sleeve", "blue T-shirt"),
    "M073": (L, FWD, "arm in a beige jacket sleeve with a white cuff", "white background"),
    "M074": (R, LOW, "arm in a short dark blue sleeve", "green lawn"),
    "M075": (L, LOW, "bare arm with a purple fluffy wristband", "grass and asphalt"),
    "M076": (L, CHEST, "arm in a short white sleeve", "white T-shirt"),
    "M077": (R, CHEST, "arm in a short white sleeve", "white T-shirt"),
    "M078": (R, FWD, "arm in a white coverall sleeve", "white background"),
    "M079": (L, CHEST, "arm in a short red sleeve", "red polo shirt"),
    "M080": (L, CHEST, "arm in a short yellow sleeve with a brown watch", "library shelves"),
    "M081": (L, CHEST, "arm in a short black sleeve", "black T-shirt"),
    "M082": (R, LOW, "bare arm", "dark green trees"),
    "M083": (L, CHEST, "arm in a black suit sleeve", "white shirt and black suit"),
    "M084": (R, RAISE, "arm in a wide white sleeve", "bright glass doors"),
    "M085": (R, CHEST, "arm in a wide white silk sleeve", "white silk shirt"),
    "M086": (L, CHEST, "arm in a short white sleeve with a silver watch", "white T-shirt"),
    "S002": (R, CHEST, "bare arm", "yellow running top"),
    "S003": (L, CHEST, "bare arm", "white running top"),
    "S004": (L, FWD, "arm in a short black sleeve", "dark screen"),
    "S007": (L, RAISE, "arm in a rolled-up white sleeve", "red wooden doors"),
    "S008": (L, CHEST, "arm in a pale shirt sleeve", "pale shirt"),
    "S010": (L, RAISE, "arm in a dark sweater sleeve", "light green wall"),
    "S012": (L, CHEST, "arm in a black suit sleeve", "black suit"),
    "S013": (L, RAISE, "arm in a black suit sleeve", "pale screen"),
    "S017": (L, FWD, "arm in a grey shirt sleeve", "bar shelves"),
    "S018": (L, FWD, "arm in a blue sweater sleeve", "bright screen"),
    "S021": (L, FWD, "arm in a black jacket sleeve", "beige wall"),
    "S022": (R, LOW, "arm in a short light blue sleeve", "green lawn"),
    "S023": (L, RAISE, "bare arm", "pavement"),
    "S024": (L, LOW, "arm in a short dark sleeve", "white wall"),
    "S025": (R, LOW, "arm in a short grey sleeve", "dark trousers"),
    "S026": (L, CHEST, "arm with a silver bracelet", "orange top"),
    "S027": (L, LOW, "arm in a short white sleeve with a watch", "dark ground"),
    "S028": (R, LOW, "arm in a wide white sleeve", "green trees"),
    "S029": (R, FWD, "arm in a grey sweater sleeve", "green lawn"),
    "S030": (R, HIGH, "bare arm with a red wristband", "wooden wall"),
}


def prompt(cid, kind, wording):
    side, pose, sleeve, back = P[cid]
    if wording == "train":
        return f"the person's {side} arm {pose}, the hand gripping {OBJ[kind]}, photo"
    if wording == "e1":
        return f"their {sleeve} {FREE[pose]}, their hand holding {OBJ[kind]}, {back} behind, photo"
    raise ValueError(wording)
