import os
from dotenv import load_dotenv

load_dotenv()
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import logging
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, Response
import tensorflow as tf
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, AllChem, Lipinski
except ImportError:
    Chem = Descriptors = AllChem = Lipinski = None
from Bio.PDB import PDBIO
from PeptideBuilder import Geometry
import PeptideBuilder
from CNN_feature import (
    aac_new,
    dpc_new,
    compute_pcp,
    compute_pharmacophore,
    compute_pharmacophore_dict,
    compute_model_extra_features,
    compute_model_extra_features_dict,
    AMINO_ACIDS,
    AMINO_ACID_NAMES,
    PCP_GROUPS,
)



# Initialize Flask app
app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set up static directory for images
IMAGE_DIR = "static/images"
os.makedirs(IMAGE_DIR, exist_ok=True)

# Set up directory for storing feature CSVs
FEATURE_DIR = os.path.join("static", "features")
os.makedirs(FEATURE_DIR, exist_ok=True)

# Load dataset
def load_dataset():
    try:
        data = pd.read_csv("pepacp(2348).csv", encoding="utf-8", low_memory=False)
        rename_mapping = {
            "Molecular_Weight": "Molecular Weight",
            "Activity against": "Activity",
            "PMID": "Reference"
        }
        data.rename(columns=rename_mapping, inplace=True)

        required_columns = {"Peptide ID", "Peptide Name", "Sequence", "Molecular Weight", "Charge", "Reference"}
        for col in required_columns - set(data.columns):
            data[col] = "N/A"

        data.fillna("N/A", inplace=True)
        data["Peptide ID"] = data["Peptide ID"].astype(str)
        logger.info("✅ Dataset loaded successfully.")
        return data
    except Exception as e:
        logger.error(f"❌ Error loading dataset: {e}")
        return pd.DataFrame(columns=list(required_columns))
    
def load_model_and_scaler():
    """Load the pre-trained model and scaler."""
    try:
        model = tf.keras.models.load_model("acp_model11.keras", compile=False)
        scaler = joblib.load("scaler11.pkl") if os.path.exists("scaler11.pkl") else None
        if scaler and not hasattr(scaler, "mean_"):
            logger.error("❌ Scaler not fitted.")
            scaler = None
        logger.info(f"✅ Model loaded: {model}")
        logger.info(f"✅ Scaler loaded: {scaler}")
        return model, scaler
    except Exception as e:
        logger.error(f"❌ Model/Scaler loading error: {e}")
        return None, None
    
model, scaler = load_model_and_scaler()

def predict_acp_from_sequence(sequence, model, scaler):
    """Run feature extraction and prediction."""
    aac = aac_new(sequence)
    dpc = dpc_new(sequence)
    pcp = compute_pcp(sequence)
    ph4 = compute_pharmacophore(sequence)

    model_extras = compute_model_extra_features(sequence)
    features = np.concatenate([aac, dpc, pcp, ph4, model_extras])
    features = features.reshape(1, -1)
    features_scaled = scaler.transform(features)
    features_scaled = features_scaled.reshape((1, 456, 1))

    prediction = model.predict(features_scaled)
    pred_label = "ACP" if prediction[0][0] > 0.5 else "Non-ACP"
    return pred_label

@app.route("/")
def ind():
    return render_template("ind.html")

@app.route("/index")
def home():
    return render_template("index.html")


data = load_dataset()
 # Adjust path as needed


@app.route("/search")
def search():
    query = request.args.get("query", "").strip().lower()
    if not query:
        return render_template("downloads.html", peptides=[], message="Enter a valid search query.")

    filtered_data = data[
        data["Peptide Name"].str.lower().str.contains(query, na=False) | 
        data["Peptide"].str.lower().str.contains(query, na=False)
    ]
    return render_template("downloads.html", peptides=filtered_data.to_dict(orient="records"))

@app.route("/peptide/<pepid>")
def peptide_detail(pepid):
    peptide = data[data["Peptide ID"] == pepid].to_dict(orient="records")
    return render_template("peptide_detail.html", peptide=peptide[0]) if peptide else jsonify({"error": "Peptide not found"}), 404


@app.route("/", methods=["GET", "POST"])

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get('sequence'), str):
            return jsonify({"error": "A peptide sequence is required"}), 400

        sequence = ''.join(data['sequence'].split()).upper()
        
        if not sequence:
            return jsonify({"error": "Sequence is empty"}), 400

        if any(residue not in "ACDEFGHIKLMNPQRSTVWY" for residue in sequence):
            return jsonify({"error": "Sequence contains invalid amino acids"}), 400

        if model is None or scaler is None:
            return jsonify({"error": "Prediction model is unavailable"}), 503
        
        prediction = predict_acp_from_sequence(sequence, model, scaler)
        return jsonify({"prediction": prediction})
    
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return jsonify({"error": "Internal server error"}), 500



@app.route("/prediction")
def prediction():
    return render_template("prediction.html")

# ----------------- Feature Download -----------------

@app.route('/download_features')
def download_features():
    try:
        feature_file = os.path.join("static", "features", "sequence_features.csv")
        return send_file(feature_file, as_attachment=True,
                         download_name="sequence_features.csv",
                         mimetype='text/csv')
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ----------------- Feature Page (manual POST) -----------------
@app.route('/features', methods=['POST'])
def features():
    try:
        print("==> Step 1: Getting sequence")
        sequence = request.form.get('sequence', '').strip().upper()
        if not sequence:
            raise ValueError("No sequence provided.")
        print(f"==> Sequence: {sequence}")

        print("==> Step 2: Extracting AAC")
        aac_features = list(aac_new(sequence))
        print("AAC done")

        print("==> Step 3: Extracting DPC")
        dpc_features = list(dpc_new(sequence))
        print("DPC done")

        print("==> Step 4: Extracting PCP")
        pcp_features = list(compute_pcp(sequence))
        print("PCP done")

        print("==> Step 5: Extracting Pharma")
        pharma_data = {
            f"Pharmacophore: {name}": value
            for name, value in compute_pharmacophore_dict(sequence).items()
        }
        pharma_features = list(pharma_data.values())
        model_extra_data = compute_model_extra_features_dict(sequence)
        print("Pharma done")

        aac_labels = [f"AAC: {AMINO_ACID_NAMES[aa]}" for aa in AMINO_ACIDS]
        dpc_labels = [
            f"DPC: {AMINO_ACID_NAMES[first]} - {AMINO_ACID_NAMES[second]}"
            for first in AMINO_ACIDS
            for second in AMINO_ACIDS
        ]
        pcp_labels = list(PCP_GROUPS)[:len(pcp_features)]
        aac_data = dict(zip(aac_labels, aac_features))
        dpc_data = dict(zip(dpc_labels, dpc_features))
        pcp_data = dict(zip(pcp_labels, pcp_features))
        all_features = {
            **aac_data,
            **dpc_data,
            **pcp_data,
            **pharma_data,
            **model_extra_data,
        }
        non_zero_labels = [k for k, v in all_features.items() if v != 0]
        non_zero_values = [float(v) for v in all_features.values() if v != 0]

        print("==> Rendering features.html")

        return render_template(
            "features.html",
            sequence=sequence,
            aac=aac_features,
            dpc=dpc_features,
            pcp=pcp_features,
            pharmacophore=pharma_features,
            full_feature_items=list(all_features.items()),
            feature_presence={
                'aac': any(aac_features),
                'dpc': any(dpc_features),
                'pcp': any(pcp_features),
                'pharmacophore': any(pharma_features)
            },
            non_zero_labels=non_zero_labels,
            non_zero_values=non_zero_values
        )

    except Exception as e:
        print("❌ Caught error in features route:", e)
        logger.error(f"❌ Features page error: {e}")
        return render_template("prediction.html", error="Error displaying features.")


UPLOAD_FOLDER = os.path.join("static")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Compute molecular properties
def get_properties(mol):
    return {
        "Molecular Weight": round(Descriptors.MolWt(mol), 3),
        "LogP (Hydrophobicity)": round(Descriptors.MolLogP(mol), 5),
        "H-Bond Donors": Lipinski.NumHDonors(mol),
        "H-Bond Acceptors": Lipinski.NumHAcceptors(mol),
        "TPSA (Polar Surface Area)": round(Descriptors.TPSA(mol), 3),
        "Rotatable Bonds": Lipinski.NumRotatableBonds(mol)
    }

# Convert peptide sequence to 3D molecule using PeptideBuilder and RDKit
def peptide_to_mol(sequence):
    try:
        if Chem is None:
            raise RuntimeError("RDKit is required for peptide structure generation.")

        sequence = sequence.strip().upper().replace(" ", "").replace("\n", "")
        valid_aa = "ACDEFGHIKLMNPQRSTVWY"
        if not all(residue in valid_aa for residue in sequence):
            raise ValueError("Sequence contains invalid amino acids.")
        if len(sequence) > 50:
            raise ValueError("Sequence too long (limit: 50 amino acids).")

        # Build 3D structure
        geo = Geometry.geometry(sequence[0])
        structure = PeptideBuilder.initialize_res(geo)
        for aa in sequence[1:]:
            geo = Geometry.geometry(aa)
            PeptideBuilder.add_residue(structure, geo)

        # Save PDB file
        pdb_path = os.path.join(UPLOAD_FOLDER, "peptide.pdb")
        io = PDBIO()
        io.set_structure(structure)
        io.save(pdb_path)

        # Convert to RDKit mol
        rdkit_mol = Chem.MolFromPDBFile(pdb_path, removeHs=False)
        if rdkit_mol is None:
            raise ValueError("Failed to parse peptide into RDKit molecule.")

        Chem.SanitizeMol(rdkit_mol)
        AllChem.EmbedMolecule(rdkit_mol)
        AllChem.UFFOptimizeMolecule(rdkit_mol)

        # Save MOL file for 3Dmol.js
        mol_path = os.path.join(UPLOAD_FOLDER, "peptide_3d.mol")
        Chem.MolToMolFile(rdkit_mol, mol_path)

        return rdkit_mol

    except Exception as e:
        return str(e)


@app.route("/structure_prediction")
def structure_page():
    return render_template("structure_prediction.html")


@app.route("/predict_structure", methods=["POST"])
def predict_structure():
    sequence = request.form["sequence"]
    vis_type = request.form["vis_type"]

    mol = peptide_to_mol(sequence)
    if isinstance(mol, str):  # Error
        return render_template("structure_prediction.html", error=mol)

    properties = get_properties(mol)
    mol_block = Chem.MolToMolBlock(mol)

    return render_template("structure_prediction.html",
                           vis_type=vis_type,
                           properties=properties,
                           mol_block=mol_block,
                           sequence=sequence)


@app.route('/download_molblock', methods=['POST'])
def download_molblock():
    mol_block = request.form['mol_block']
    return Response(
        mol_block,
        mimetype='chemical/x-mdl-molfile',
        headers={"Content-Disposition": "attachment;filename=peptide_structure.mol"}
    )

    
if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "0").lower() in {"1", "true", "yes", "on"},
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
    )
