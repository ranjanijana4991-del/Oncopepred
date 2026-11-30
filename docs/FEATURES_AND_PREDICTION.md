# Feature Values and Prediction Flow

This document describes the primary Flask app in `Oncopepred/app.py` and its feature implementation in `Oncopepred/CNN_feature.py`.

## End-to-end flow

1. The user enters a peptide sequence on the prediction page. The browser accepts the 20 standard amino acids in upper- or lowercase.
2. The browser sends the sequence as JSON to `POST /predict`.
3. The server removes whitespace, converts letters to uppercase, rejects an empty sequence or any character outside the 20 standard amino acids, and checks that the model and scaler loaded.
4. `predict_acp_from_sequence()` calculates 456 ordered values from that sequence.
5. The loaded `StandardScaler` transforms each value using its stored feature statistics. The scaled vector is reshaped to `(1, 456, 1)` for the CNN.
6. The Keras model returns two softmax outputs. The current app maps output index 0 greater than `0.5` to `ACP`; otherwise it returns `Non-ACP`. The API returns the class label, not the two scores.
7. The “View Extracted Features” form sends the same sequence to `POST /features`. That route recalculates the values and renders them. The chart omits zero values; the full feature table shows all 456 values.

The app does not train the model for each request. It loads `acp_model11.keras` and `scaler11.pkl` at startup and uses them for inference. The dataset CSV is used for the search/detail pages, not for this feature calculation.

## Feature vector layout

The scaler and model expect exactly 456 values, in this order:

| Block | Count | Calculation |
| --- | ---: | --- |
| Amino acid composition (AAC) | 20 | Count of each residue divided by sequence length. |
| Dipeptide composition (DPC) | 400 | Count of each adjacent residue pair divided by the number of valid adjacent pairs. |
| Physicochemical groups (PCP) | 20 | Count of residues in each configured group divided by sequence length. |
| Core pharmacophore classes | 6 | Count of residues in each supplied pharmacophore class divided by sequence length. |
| Legacy model extras | 10 | Sequence length and nine residue fractions, retained for compatibility with the fitted scaler/model. |
| **Total** | **456** | |

For an input with length $L$, each composition/group fraction is `matching residues / L`. For standard amino-acid input, DPC has $L-1$ adjacent pairs when $L \ge 2$. DPC returns zeros for a one-residue sequence. Floating-point sums may differ from 1 by a tiny rounding error.

## AAC values

The feature page now displays full residue names rather than one-letter AAC labels. The feature positions follow this fixed order:

| Position | Displayed residue |
| ---: | --- |
| 1 | Alanine |
| 2 | Cysteine |
| 3 | Aspartic acid |
| 4 | Glutamic acid |
| 5 | Phenylalanine |
| 6 | Glycine |
| 7 | Histidine |
| 8 | Isoleucine |
| 9 | Lysine |
| 10 | Leucine |
| 11 | Methionine |
| 12 | Asparagine |
| 13 | Proline |
| 14 | Glutamine |
| 15 | Arginine |
| 16 | Serine |
| 17 | Threonine |
| 18 | Valine |
| 19 | Tryptophan |
| 20 | Tyrosine |

A value of `0.25` means that residue is one quarter of the sequence. A value of zero means the sequence contains none of that residue. AAC fractions sum to approximately 1 for a valid nonempty sequence.

## DPC values

DPC means dipeptide composition: adjacent pairs, not all combinations of residues at any distance. The 400 positions are ordered by the same 20-residue order above in both pair positions. The page displays pair names using full residue names, for example `DPC: Alanine - Histidine`.

For `AHNHSPV`, the adjacent pairs are `AH`, `HN`, `NH`, `HS`, `SP`, and `PV`. Each occurs once, so each corresponding DPC value is `1/6`; all other pair values are zero. For sequences with at least two valid residues, DPC values sum to approximately 1.

## PCP values

Each PCP value is the fraction of sequence residues in that property group. Groups can overlap, so PCP values do not have to sum to 1.

| Property | Included residues, written as full names |
| --- | --- |
| Positively charged | Lysine, Arginine |
| Negatively charged | Aspartic acid, Glutamic acid |
| Neutral charge | Asparagine, Glutamine |
| Polar | Serine, Threonine, Asparagine, Glutamine |
| Non-polar | Glycine, Alanine, Valine, Leucine, Isoleucine, Proline, Phenylalanine, Methionine, Tryptophan, Cysteine |
| Aliphatic | Glycine, Alanine, Valine, Leucine, Methionine, Isoleucine |
| Cyclic | Proline |
| Aromatic | Phenylalanine, Tryptophan, Tyrosine, Histidine |
| Acidic | Aspartic acid, Glutamic acid |
| Basic | Lysine, Arginine, Histidine |
| Hydrophobic | Alanine, Phenylalanine, Isoleucine, Leucine, Methionine, Proline, Valine, Tryptophan |
| Hydrophilic | Arginine, Asparagine, Aspartic acid, Glutamine, Glutamic acid, Glycine, Histidine, Lysine, Proline, Serine, Threonine, Tyrosine |
| Tiny | Alanine, Glycine, Aspartic acid, Serine, Cysteine |
| Hydroxylic | Serine, Threonine, Tyrosine |
| Sulfur containing | Cysteine, Methionine |
| Helix forming | Alanine, Glutamic acid, Histidine, Leucine, Lysine, Methionine, Glutamine, Arginine |
| Strand forming | Valine, Isoleucine, Tyrosine, Cysteine, Tryptophan, Threonine, Phenylalanine |
| Coil forming | Proline, Glycine, Asparagine, Aspartic acid |
| Buried residues | Alanine, Isoleucine, Leucine, Phenylalanine, Tryptophan, Valine |
| Exposed residues | Arginine, Asparagine, Aspartic acid, Glutamine, Glutamic acid, Lysine, Proline, Serine, Threonine, Tyrosine |

## Pharmacophore values

The six displayed pharmacophore values use the requested side-chain membership. These are sequence-level fractions, not 3D geometric pharmacophore measurements. The classes overlap; for example, tryptophan contributes to HBD, hydrophobic, and aromatic fractions.

| Display name | Included residues | Meaning |
| --- | --- | --- |
| Hydrogen Bond Donor (HBD) | Serine, Threonine, Tyrosine, Cysteine, Histidine, Asparagine, Glutamine, Lysine, Arginine, Tryptophan | Fraction of sequence residues designated as side-chain hydrogen-bond donors by this feature definition. |
| Hydrogen Bond Acceptor (HBA) | Serine, Threonine, Tyrosine, Asparagine, Glutamine, Aspartic acid, Glutamic acid, Histidine | Fraction designated as side-chain hydrogen-bond acceptors. |
| Positive Ionizable / Cationic | Lysine, Arginine, Histidine | Fraction in the positive/cationic group specified for this feature set. |
| Negative Ionizable / Anionic | Aspartic acid, Glutamic acid | Fraction in the negative/anionic group. |
| Hydrophobic | Alanine, Valine, Leucine, Isoleucine, Methionine, Phenylalanine, Tyrosine, Tryptophan, Proline | Fraction in the supplied hydrophobic group. |
| Aromatic / Pi-stacking | Phenylalanine, Tyrosine, Tryptophan, Histidine | Fraction with aromatic side chains in the supplied definition. |

These groups implement the supplied residue lists. The calculation does not infer protonation from pH, molecular structure, or solvent environment.

## Legacy model extras

These ten inputs are not additional pharmacophore classes. They remain in the model vector because the existing model and scaler each require 456 input features.

| Order | Display name | Calculation |
| ---: | --- | --- |
| 1 | Peptide length (residues) | Number of residues, not a fraction. |
| 2 | Glycine fraction | Glycine count divided by sequence length. |
| 3 | Proline fraction | Proline count divided by sequence length. |
| 4 | Tryptophan fraction | Tryptophan count divided by sequence length. |
| 5 | Tyrosine fraction | Tyrosine count divided by sequence length. |
| 6 | Phenylalanine fraction | Phenylalanine count divided by sequence length. |
| 7 | Lysine fraction | Lysine count divided by sequence length. |
| 8 | Arginine fraction | Arginine count divided by sequence length. |
| 9 | Aspartic acid fraction | Aspartic acid count divided by sequence length. |
| 10 | Glutamic acid fraction | Glutamic acid count divided by sequence length. |

## How the model result is produced

The ordered 456 raw values are passed through the saved `StandardScaler`. Conceptually, each scaled value is `(raw value - stored training mean) / stored training scale`; the means and scales come from `scaler11.pkl`. The normalized values are reshaped into one sample with 456 positions and one channel.

The Keras model has input shape `(batch, 456, 1)` and output shape `(batch, 2)`. Its final activation is softmax, so it produces two class scores. The current app checks the first score: above `0.5` becomes `ACP`; otherwise it becomes `Non-ACP`. The app does not display the score or retrain the model during prediction. The exact mapping of output index 0 to the training label depends on the model's training label convention; the application code assumes index 0 is ACP.

## Why one-letter codes remain in code

The web page now uses full residue names for AAC and DPC labels. The calculator still needs standard one-letter residue codes internally because peptide input is conventionally a sequence of those codes, the validation checks that alphabet, and the model/scaler require the established feature order. Removing those codes from the calculation would change the input vector and make the saved model incompatible. The mapping from internal codes to visible names is in `CNN_feature.py`.
