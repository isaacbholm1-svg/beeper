"""Build the vocabulary: ImageNet-21k's pruned class list plus modern extras,
arranged by WordNet's is-a hierarchy so the app can say "dog" when it is not
sure which breed.

Usage: build_vocab.py <timm _info dir> <nltk data dir> <out.json>
"""
import json
import sys
from pathlib import Path

import nltk
from nltk.corpus import wordnet as wn

# People are deliberately collapsed to one label: WordNet's person subtree is
# full of slurs and guesses about strangers.
PERSON = "person.n.01"

# Only things a camera can point at.
ROOTS = ["physical_entity.n.01", "food.n.01", "food.n.02"]
DROP_SUBTREES = [PERSON, "body_part.n.01", "process.n.06", "geological_time.n.01"]

# Real WordNet nodes, but useless or odd as an answer to "what is this?".
TOO_GENERAL = set("""
entity physical_entity object whole artifact instrumentality living_thing organism
matter substance solid part causal_agent thing unit commodity consumer_goods
device equipment structure covering creation article product material
chordate vertebrate placental carnivore ungulate even-toed_ungulate odd-toed_ungulate
domestic_animal vascular_plant herb woody_plant angiosperm spermatophyte
invertebrate arthropod aquatic_vertebrate amniote young male female
foodstuff nutriment ingredient conveyance system implement area surface way
mechanism container restraint support natural_object plant_part plant_organ
reproductive_structure protective_covering fabric_covering enclosure biped
hoofed_mammal game work_animal offspring collection assembly facility
geological_formation location region passage opening obstruction supporting_structure
instrument connection craft self-propelled_vehicle basidiomycete eukaryote benthos cell
carcase electronic_device mechanical_device establishment young_mammal attire
furnishing housing natural_elevation building_complex course body base back
elasmobranch hydrozoan scute encolure course control sweet weaponry automation
""".split())

# Labels whose first WordNet lemma is not what people say.
RENAME = {
    "cock.n.04": "rooster", "cock.n.05": "rooster", "ass.n.03": "donkey",
    "domestic_ass.n.01": "donkey", "cellular_telephone.n.01": "mobile phone",
    "domestic_cat.n.01": "cat", "beverage.n.01": "drink", "sofa.n.01": "couch",
    "motor_vehicle.n.01": "motor vehicle", "airplane.n.01": "airplane",
    "face_fungus.n.01": "beard", "tv.n.01": "television",
    "passerine.n.01": "songbird", "chelonian.n.01": "turtle or tortoise",
    "dipterous_insect.n.01": "fly-like insect", "equine.n.01": "horse-like animal",
    "lepidopterous_insect.n.01": "butterfly or moth", "agaric.n.02": "gilled mushroom",
    "canine.n.02": "dog-like animal", "feline.n.01": "cat-like animal",
}


def wnids(path):
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def main(info, nltk_dir, out):
    info = Path(info)
    nltk.data.path.insert(0, str(nltk_dir))
    dropped = {wn.synset(s) for s in DROP_SUBTREES}
    roots = {wn.synset(s) for s in ROOTS}

    in1k = wnids(info / "imagenet_synsets.txt")
    # Pruned 21k list, plus the 1k classes, which must all be present to evaluate.
    ids = list(dict.fromkeys(wnids(info / "imagenet21k_miil_synsets.txt") + in1k))

    synsets = {}
    for wnid in ids:
        s = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
        ancestors = set(s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()))
        if wnid not in in1k:
            if s in dropped or ancestors & dropped or not (ancestors | {s}) & roots:
                continue
            if s.lemma_names()[0] in TOO_GENERAL:
                continue
        synsets[s] = (wnid, ancestors)
    synsets[wn.synset(PERSON)] = ("n00007846", set())

    index = {s: i for i, s in enumerate(synsets)}
    labels = []
    for s, (wnid, ancestors) in synsets.items():
        name = RENAME.get(s.name(), s.lemma_names()[0].replace("_", " "))
        parents = s.hypernyms()
        labels.append({
            "name": name, "wnid": wnid, "synset": s.name(),
            "aliases": [n.replace("_", " ") for n in s.lemma_names()[1:3]],
            "kind": parents[0].lemma_names()[0].replace("_", " ") if parents else "",
            "depth": s.max_depth(),
            "ancestors": sorted(index[a] for a in ancestors if a in index),
        })

    for line in Path(__file__).with_name("extra_labels.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, parent = (x.strip() for x in line.split("|"))
        p = wn.synset(parent)
        chain = {p, *p.closure(lambda x: x.hypernyms())}
        labels.append({
            "name": name, "wnid": "", "synset": "", "aliases": [],
            "kind": p.lemma_names()[0].replace("_", " "), "depth": p.max_depth() + 1,
            "ancestors": sorted(index[a] for a in chain if a in index),
        })

    # Two senses can share a name ("crane"); show the kind to tell them apart.
    seen = {}
    for l in labels:
        seen.setdefault(l["name"].lower(), []).append(l)
    for l in labels:
        dup = len(seen[l["name"].lower()]) > 1
        l["display"] = f'{l["name"]} ({l["kind"]})' if dup and l["kind"] else l["name"]

    Path(out).write_text(json.dumps(labels, indent=0))
    print(f"{len(labels)} labels; {sum(l['wnid'] in set(in1k) for l in labels)} from ImageNet-1k")


if __name__ == "__main__":
    main(*sys.argv[1:4])
