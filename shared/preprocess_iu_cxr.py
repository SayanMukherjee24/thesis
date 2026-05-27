import os
import xml.etree.ElementTree as ET
import pandas as pd
from tqdm import tqdm

def parse_report(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Extract Patient ID / Image IDs
        image_ids = []
        for parent_image in root.findall(".//parentImage"):
            img_id = parent_image.attrib.get("id")
            if img_id:
                image_ids.append(img_id)
                
        # Extract Findings & Impression
        findings = ""
        impression = ""
        for abstract_text in root.findall(".//AbstractText"):
            label = abstract_text.attrib.get("Label")
            if label == "FINDINGS" and abstract_text.text:
                findings = abstract_text.text.strip()
            elif label == "IMPRESSION" and abstract_text.text:
                impression = abstract_text.text.strip()
                
        # Extract MeSH Term / Diagnosis tags
        mesh_terms = []
        for mesh in root.findall(".//mesh"):
            major = mesh.find("major")
            if major is not None and major.text:
                mesh_terms.append(major.text.strip().lower())
                
        return {
            "xml_file": os.path.basename(xml_path),
            "image_ids": image_ids,
            "findings": findings,
            "impression": impression,
            "mesh_terms": mesh_terms
        }
    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")
        return None

def main():
    reports_dir = "/Users/sayan/Desktop/thesis/data/iu-cxr/reports/ecgen-radiology"
    output_csv = "/Users/sayan/Desktop/thesis/data/iu-cxr/preprocessed_reports.csv"
    
    if not os.path.exists(reports_dir):
        print(f"Reports directory {reports_dir} does not exist. Please run the download script first.")
        return
        
    xml_files = [os.path.join(reports_dir, f) for f in os.listdir(reports_dir) if f.endswith(".xml")]
    print(f"Found {len(xml_files)} XML report files.")
    
    parsed_data = []
    for xml_path in tqdm(xml_files, desc="Parsing XMLs"):
        res = parse_report(xml_path)
        if res and res["image_ids"]:  # Only keep reports associated with at least one image
            parsed_data.append(res)
            
    df = pd.DataFrame(parsed_data)
    
    # Simple rule-based labeling derived from MeSH terms (CheXpert disease mapping)
    target_diseases = [
        "cardiomegaly", "consolidation", "infiltration", 
        "pneumonia", "effusion", "pneumothorax", "edema"
    ]
    
    for disease in target_diseases:
        df[disease] = df["mesh_terms"].apply(lambda terms: 1 if any(disease in t for t in terms) else 0)
        
    print(df.shape)
    print(df.head())
    print(df.columns.tolist())
    df.to_csv(output_csv, index=False)
    print(f"Preprocessed {len(df)} records. Saved to {output_csv}")

if __name__ == "__main__":
    main()
