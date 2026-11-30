import numpy as np
from collections import Counter

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AMINO_ACID_NAMES = dict(zip(
    AMINO_ACIDS,
    (
        "Alanine", "Cysteine", "Aspartic acid", "Glutamic acid", "Phenylalanine",
        "Glycine", "Histidine", "Isoleucine", "Lysine", "Leucine", "Methionine",
        "Asparagine", "Proline", "Glutamine", "Arginine", "Serine", "Threonine",
        "Valine", "Tryptophan", "Tyrosine",
    ),
))

PCP_GROUPS = {
    "Positively_charge": set("KR"),
    "Negatively_charge": set("DE"),
    "Neutral_charge": set("NQ"),
    "Polar": set("STNQ"),
    "Non_polar": set("GAVLIPFMWC"),
    "Aliphatic": set("GAVLMI"),
    "Cyclic": set("P"),
    "Aromatic": set("FWYH"),
    "Acidic": set("DE"),
    "Basic": set("KRH"),
    "Hydrophobic": set("AFILMPVW"),
    "Hydrophilic": set("RNDQEGHKPSTY"),
    "Tiny": set("AGDSC"),
    "Hydroxylic": set("STY"),
    "Sulfur": set("CM"),
    "Helix": set("AEHLKMQR"),
    "Strand": set("VIYCWTF"),
    "Coil": set("PGND"),
    "Buried": set("AILFWV"),
    "Exposed": set("RNDQEKPSTY")
}

def aac_new(sequence):
    sequence = sequence.upper()
    length = len(sequence)

    if length == 0:
        return np.zeros(20)

    counts = Counter(sequence)

    return np.array(
        [counts.get(aa, 0) / length for aa in AMINO_ACIDS],
        dtype=np.float32
    )

DIP_INDEX = {
    aa1 + aa2: idx
    for idx, (aa1, aa2)
    in enumerate([(a, b) for a in AMINO_ACIDS for b in AMINO_ACIDS])
}

def dpc_new(sequence):
    sequence = sequence.upper()

    dpc = np.zeros(400, dtype=np.float32)

    if len(sequence) < 2:
        return dpc

    total = 0

    for i in range(len(sequence) - 1):
        dipep = sequence[i:i+2]

        if dipep in DIP_INDEX:
            dpc[DIP_INDEX[dipep]] += 1
            total += 1

    if total > 0:
        dpc /= total

    return dpc

def compute_pcp(sequence):
    sequence = sequence.upper()

    if len(sequence) == 0:
        return np.zeros(20)

    length = len(sequence)

    values = []

    for residues in list(PCP_GROUPS.values())[:20]:
        count = sum(aa in residues for aa in sequence)
        values.append(count / length)

    return np.array(values, dtype=np.float32)

PHARMACOPHORE_FEATURES = (
    ("Hydrogen Bond Donor (HBD)", "STYCHNQKRW", "Ser, Thr, Tyr, Cys, His, Asn, Gln, Lys, Arg, Trp"),
    ("Hydrogen Bond Acceptor (HBA)", "STYNQDEH", "Ser, Thr, Tyr, Asn, Gln, Asp, Glu, His"),
    ("Positive Ionizable / Cationic", "KRH", "Lys, Arg, His"),
    ("Negative Ionizable / Anionic", "DE", "Asp, Glu"),
    ("Hydrophobic", "AVLIMFWYP", "Ala, Val, Leu, Ile, Met, Phe, Tyr, Trp, Pro"),
    ("Aromatic / π-Stacking", "FYWH", "Phe, Tyr, Trp, His"),
)
PHARMACOPHORE_FEATURE_NAMES = tuple(item[0] for item in PHARMACOPHORE_FEATURES)
MODEL_EXTRA_FEATURE_NAMES = (
    "Peptide length (residues)", "Glycine fraction", "Proline fraction",
    "Tryptophan fraction", "Tyrosine fraction", "Phenylalanine fraction",
    "Lysine fraction", "Arginine fraction", "Aspartic acid fraction",
    "Glutamic acid fraction",
)


def compute_pharmacophore(sequence):
    """Return fractions for the six defined pharmacophore classes."""
    sequence = sequence.upper()
    length = len(sequence)
    if not length:
        return np.zeros(len(PHARMACOPHORE_FEATURE_NAMES), dtype=np.float32)

    core_features = [
        sum(residue in residues for residue in sequence) / length
        for _, residues, _ in PHARMACOPHORE_FEATURES
    ]
    return np.asarray(core_features, dtype=np.float32)


def compute_model_extra_features(sequence):
    """Return ten legacy model inputs kept separate from pharmacophore classes."""
    sequence = sequence.upper()
    length = len(sequence)
    if not length:
        return np.zeros(10, dtype=np.float32)
    return np.asarray(
        [length, *(sequence.count(residue) / length for residue in "GPWYFKRDE")],
        dtype=np.float32,
    )


def compute_model_extra_features_dict(sequence):
    """Return the legacy model inputs keyed by full descriptive names."""
    values = compute_model_extra_features(sequence)
    return dict(zip(MODEL_EXTRA_FEATURE_NAMES, map(float, values)))


def compute_pharmacophore_dict(sequence):
    """Return pharmacophore values keyed by their display names."""
    values = compute_pharmacophore(sequence)
    return dict(zip(PHARMACOPHORE_FEATURE_NAMES, map(float, values)))

def extract_features(sequence):
    aac = aac_new(sequence)
    dpc = dpc_new(sequence)
    pcp = compute_pcp(sequence)
    pharma = compute_pharmacophore(sequence)
    model_extras = compute_model_extra_features(sequence)

    features = np.concatenate(
        [aac, dpc, pcp, pharma, model_extras]
    )

    return features.astype(np.float32)
