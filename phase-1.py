"""
Merge per-bias CSV files into a combined dataset.

Expect per-class CSVs like:
  cognitive-bias.csv (or cognitive.csv)
  fake-news.csv
  gender-bias.csv
  hate-speech.csv
  linguistic.csv
  political.csv
  racial.csv
  text-level.csv

Each file should contain at least:
  - id (optional)
  - text (required)
  - label (0/1 or similar) OR absence of label column implies all rows are positives for that class
  - dataset_id (optional)

What the script does:
  1. Loads all CSVs in input_dir matching *.csv.
  2. Infers class name from filename (prefix).
  3. For each file, produces canonical rows: (id, text, source_class, source_label, dataset_id).
     If label column missing, assumes rows are positive examples for that class (label=1).
  4. Merge all rows by text (exact match) to produce:
     - multi-hot vector per row for all classes (multilabel)
     - multiclass label if the row has exactly one positive class (or "conflict" otherwise)
  5. Outputs:
     - merged_full.csv (original rows + provenance)
     - merged_multilabel.csv (unique texts + multi-hot columns)
     - merged_multiclass.csv (unique texts + single-class label where possible)
     - conflict_rows.csv (rows with >1 positive class)
     - label2id.json
     - phase1_combined_report.json
  6. Optional: train/val/test split (stratified where possible)

Usage:
  python3 phase-1.py --input_dir datasets/labelled/bias-class --outdir datasets/labelled/bias-class/combined --text-col text --id-col id

"""

import os
import argparse
import pandas as pd
import json
from collections import defaultdict, Counter
import re
from sklearn.model_selection import train_test_split

def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        try:
            return pd.read_csv(path, encoding='utf-8', engine='python')
        except Exception as e:
            raise RuntimeError(f"Failed to read {path}: {e}")

def infer_classname_from_filename(fname):
    # strip extension and common suffixes/prefixes
    base = os.path.basename(fname)
    name = os.path.splitext(base)[0]
    # transform things like "cognitive-bias" -> "cognitive"
    name = name.lower()
    name = re.sub(r'(\-|_)?bias$', '', name)
    name = name.replace('-', ' ').replace('_', ' ').strip()
    # take first token if multiple
    name = name.split()[0]
    return name

def canonicalize_text(s):
    if pd.isna(s):
        return ''
    t = str(s)
    # unify whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    # optional: lowercasing here or later (we will keep original case but use canonical for merging by exact match)
    return t

def canonicalize_id(x, prefix=None, idx=None):
    if pd.isna(x) or x == "" or str(x).lower() in ['nan', 'none']:
        if prefix is not None and idx is not None:
            return f"{prefix}-{idx:08d}"
        else:
            return None
    return str(x)

def parse_label_field(series):
    """
    Convert a series to binary labels 0/1 when possible.
    If values are strings like '0','1' or 'positive'/'negative' or 'true'/'false', try mapping.
    Returns a series of ints or None where unparseable.
    """
    def parse_one(x):
        if pd.isna(x):
            return None
        s = str(x).strip().lower()
        if s in ['1', '1.0', 'true', 't', 'yes', 'y', 'positive', 'pos', 'pos.']:
            return 1
        if s in ['0', '0.0', 'false', 'f', 'no', 'n', 'negative', 'neg']:
            return 0
        # else unknown
        try:
            # numeric check
            v = float(s)
            if v == 1.0:
                return 1
            if v == 0.0:
                return 0
        except:
            pass
        return None
    return series.apply(parse_one)

def merge_files(input_dir, outdir, text_col='text', id_col='id', assume_positive_if_no_label=True, split_ratio=(0.8,0.1,0.1), seed=42):
    os.makedirs(outdir, exist_ok=True)
    # gather CSVs
    files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.lower().endswith('.csv')]
    if len(files) == 0:
        raise RuntimeError(f"No CSV files found in {input_dir}")

    # load each file and canonicalize columns
    per_file_rows = []
    class_names = []
    load_report = {}
    for fpath in files:
        cls = infer_classname_from_filename(fpath)
        class_names.append(cls)
        df = safe_read_csv(fpath)
        original_cols = df.columns.tolist()
        # try to find text column (common possibilities)
        possible_text_cols = [c for c in original_cols if c.lower() in ['text','sentence','content','body','article']]
        if len(possible_text_cols) == 0:
            raise RuntimeError(f"Could not find text column in {fpath}. Columns: {original_cols}")
        txtc = possible_text_cols[0]
        # try to find id column
        idc = None
        if id_col in df.columns:
            idc = id_col
        else:
            possible_id_cols = [c for c in original_cols if 'id' in c.lower()]
            idc = possible_id_cols[0] if len(possible_id_cols)>0 else None
        # try to find label column
        possible_label_cols = [c for c in original_cols if 'label' in c.lower() or c.lower() in ['target','y']]
        labelc = possible_label_cols[0] if len(possible_label_cols)>0 else None
        # dataset_id optional
        dataset_col = None
        for c in original_cols:
            if c.lower() in ['dataset_id','dataset','source','src']:
                dataset_col = c
                break
        rows = []
        for i, row in df.iterrows():
            text = canonicalize_text(row[txtc])
            raw_id = row[idc] if idc is not None else None
            cid = canonicalize_id(raw_id, prefix=cls, idx=i)
            dataset_id = row[dataset_col] if dataset_col is not None else None
            label_val = None
            if labelc is not None:
                label_val = parse_label_field(pd.Series([row[labelc]])).iloc[0]
            # if label column not found and assume_positive_if_no_label True, mark as positive
            if labelc is None and assume_positive_if_no_label:
                label_val = 1
            # record
            rows.append({
                'source_file': os.path.basename(fpath),
                'source_class': cls,
                'orig_id': raw_id,
                'id': cid,
                'text': text,
                'source_label': label_val,
                'dataset_id': dataset_id
            })
        per_file_rows.append(rows)
        load_report[os.path.basename(fpath)] = {
            'n_rows': len(rows),
            'text_col': txtc,
            'id_col': idc,
            'label_col': labelc,
            'dataset_col': dataset_col
        }

    # flatten all rows
    flat_rows = []
    for rows in per_file_rows:
        flat_rows.extend(rows)
    # make DataFrame
    merged = pd.DataFrame(flat_rows)
    # drop empty texts
    merged = merged[merged['text'].str.strip().astype(bool)].reset_index(drop=True)

    # Group by exact text to aggregate sources (exact match)
    grouped = merged.groupby('text').agg({
        'id': lambda x: list(x.dropna().unique()),
        'orig_id': lambda x: list(x.dropna().unique()),
        'dataset_id': lambda x: list(x.dropna().unique()),
        'source_file': lambda x: list(x),
        'source_class': lambda x: list(x),
        'source_label': lambda x: list(x)
    }).reset_index()

    # For each grouped row compute per-class positive flags
    classes = sorted(list(set(class_names)))
    # initialize multi-hot
    for c in classes:
        grouped[f'class_{c}'] = 0

    # track provenance: for each text, which classes came from which files and labels
    def compute_class_vector(row):
        files = row['source_file']
        classes_from_files = row['source_class']
        labels = row['source_label']
        # iterate through sources
        pos_classes = []
        for sc, lab in zip(classes_from_files, labels):
            # If label is None, we treat as positive (assume_positive_if_no_label) above
            if lab is None:
                # treat as positive
                lab = 1
            if lab == 1:
                pos_classes.append(sc)
        return list(set(pos_classes))

    grouped['positive_classes'] = grouped.apply(compute_class_vector, axis=1)

    # set multi-hot
    for c in classes:
        grouped[f'class_{c}'] = grouped['positive_classes'].apply(lambda lst: 1 if c in lst else 0)

    # count positives per row
    grouped['n_positive_classes'] = grouped[[f'class_{c}' for c in classes]].sum(axis=1).astype(int)

    # Build multiclass label only if single positive class else mark as conflict or 'ambiguous'
    def make_multiclass_label(row, conflict_label='ambiguous'):
        npos = row['n_positive_classes']
        if npos == 1:
            # return the class name
            for c in classes:
                if row[f'class_{c}'] == 1:
                    return c
        elif npos == 0:
            return 'none'  # no class matched
        else:
            # conflict (multi-label present)
            return conflict_label

    grouped['multiclass_label'] = grouped.apply(make_multiclass_label, axis=1)

    # Save merged_full.csv (flatten with provenance)
    merged_full_path = os.path.join(outdir, 'merged_full.csv')
    merged.to_csv(merged_full_path, index=False)

    # Save merged_multilabel.csv (unique texts with multi-hot)
    multilabel_cols = ['text', 'id', 'dataset_id', 'n_positive_classes'] + [f'class_{c}' for c in classes] + ['source_file','source_class']
    # source_file and source_class are lists; convert to strings
    grouped['id'] = grouped['id'].apply(lambda x: ';'.join(map(str,x)) if isinstance(x,list) else (str(x) if x is not None else ''))
    grouped['dataset_id'] = grouped['dataset_id'].apply(lambda x: ';'.join(map(str,x)) if isinstance(x,list) else (str(x) if x is not None else ''))
    grouped['source_file'] = grouped['source_file'].apply(lambda x: ';'.join(map(str,x)) if isinstance(x,list) else (str(x) if x is not None else ''))
    grouped['source_class'] = grouped['source_class'].apply(lambda x: ';'.join(map(str,x)) if isinstance(x,list) else (str(x) if x is not None else ''))

    merged_multilabel_path = os.path.join(outdir, 'merged_multilabel.csv')
    save_cols = ['text','id','dataset_id','n_positive_classes'] + [f'class_{c}' for c in classes] + ['source_file','source_class','positive_classes']
    grouped.to_csv(merged_multilabel_path, columns=save_cols, index=False)

    # Save merged_multiclass.csv (only rows with multiclass_label != 'ambiguous' if user wants)
    merged_multiclass_path = os.path.join(outdir, 'merged_multiclass.csv')
    grouped.to_csv(merged_multiclass_path, columns=['text','id','dataset_id','multiclass_label','n_positive_classes','positive_classes'], index=False)

    # Save conflict rows (n_positive_classes >1)
    conflict_path = os.path.join(outdir, 'conflict_rows.csv')
    grouped[grouped['n_positive_classes'] > 1].to_csv(conflict_path, index=False)

    # Save label2id
    label2id = {c: i for i, c in enumerate(classes)}
    with open(os.path.join(outdir, 'label2id.json'), 'w', encoding='utf-8') as fh:
        json.dump(label2id, fh, indent=2)

    # Simple diagnostics
    total_unique = grouped.shape[0]
    per_class_counts = {c: int(grouped[f'class_{c}'].sum()) for c in classes}
    n_conflicts = int((grouped['n_positive_classes'] > 1).sum())
    n_none = int((grouped['n_positive_classes'] == 0).sum())

    report = {
        'n_input_files': len(files),
        'files_loaded': load_report,
        'n_raw_rows_all_files': int(merged.shape[0]),
        'n_unique_texts': int(total_unique),
        'classes': classes,
        'per_class_counts': per_class_counts,
        'n_conflict_rows': n_conflicts,
        'n_no_class_rows': n_none
    }

    # Optionally split into train/val/test
    # If number of multiclass labels (excluding 'ambiguous' and 'none') is >=2 and enough examples per class, do stratified
    # else do random split
    stratify_col = None
    # prefer multiclass_label but exclude ambiguous/none
    usable_mc = grouped[grouped['multiclass_label'].isin([c for c in classes])]
    if usable_mc.shape[0] >= 200 and len(set(usable_mc['multiclass_label'])) >= 2:
        # do stratified split on multiclass_label
        try:
            train, temp = train_test_split(usable_mc, test_size=(1 - 0.8), stratify=usable_mc['multiclass_label'], random_state=seed)
            val, test = train_test_split(temp, test_size=0.5, stratify=temp['multiclass_label'], random_state=seed+1)
            # For rows that were ambiguous or none, append to train randomly
            ambiguous = grouped[~grouped.index.isin(usable_mc.index)]
            if ambiguous.shape[0] > 0:
                amb_train = ambiguous.sample(frac=0.8, random_state=seed)
                amb_rest = ambiguous.drop(amb_train.index)
                amb_val = amb_rest.sample(frac=0.5, random_state=seed)
                amb_test = amb_rest.drop(amb_val.index)
                train = pd.concat([train, amb_train]).reset_index(drop=True)
                val = pd.concat([val, amb_val]).reset_index(drop=True)
                test = pd.concat([test, amb_test]).reset_index(drop=True)
        except Exception as e:
            # fallback random split
            train, test = train_test_split(grouped, test_size=0.2, random_state=seed)
            val, test = train_test_split(test, test_size=0.5, random_state=seed)
    else:
        # random split
        train, test = train_test_split(grouped, test_size=0.2, random_state=seed)
        val, test = train_test_split(test, test_size=0.5, random_state=seed)

    # save splits
    train.to_csv(os.path.join(outdir, 'train_multi.csv'), index=False)
    val.to_csv(os.path.join(outdir, 'val_multi.csv'), index=False)
    test.to_csv(os.path.join(outdir, 'test_multi.csv'), index=False)

    # update report with split sizes
    report['n_train'] = int(train.shape[0])
    report['n_val'] = int(val.shape[0])
    report['n_test'] = int(test.shape[0])
    report['train_class_distribution'] = {c:int(train[f'class_{c}'].sum()) for c in classes}
    report['val_class_distribution'] = {c:int(val[f'class_{c}'].sum()) for c in classes}
    report['test_class_distribution'] = {c:int(test[f'class_{c}'].sum()) for c in classes}

    # Save phase1_combined_report.json
    with open(os.path.join(outdir, 'phase1_combined_report.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)

    print("Merge complete. Outputs in:", outdir)
    print("Report summary:", json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with per-class CSV files")
    parser.add_argument("--outdir", type=str, default="combined_outputs", help="Output directory")
    parser.add_argument("--text-col", type=str, default="text", help="Name of text column in files")
    parser.add_argument("--id-col", type=str, default="id", help="Name of id column")
    parser.add_argument("--assume-positive-if-no-label", action='store_true', help="If a per-class CSV has no label column, treat rows as positive examples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits")
    args = parser.parse_args()
    merge_files(args.input_dir, args.outdir, text_col=args.text_col, id_col=args.id_col, assume_positive_if_no_label=args.assume_positive_if_no_label, seed=args.seed)
