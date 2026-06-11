import subprocess
import json
import argparse
import sys

BEIR_DATASETS = (
    'arguana',
    'dbpedia-entity',
    'fiqa',
    'scifact',
    'trec-covid',
    'trec-news',
)


def is_beir_path(*paths):
    path_text = ' '.join(str(path).lower() for path in paths)
    return any(
        f'/{dataset}/' in path_text
        or f'trec_{dataset}_methods' in path_text
        or f'eval_{dataset}_methods' in path_text
        or dataset in path_text
        for dataset in BEIR_DATASETS
    )


def run_pyserini_to_json(run_file, output_json, collection='dl20-passage', 
                         cutoff1=10, cutoff2=20, recall_cutoff=100,
                         rel_level=2):
    """
    Run pyserini and format output to match your evaluate.py JSON structure.
    
    Output format:
    {
        "query_id": {
            "RR10": value,
            "AP10": value,
            "nDCG10": value,
            "mAP": value,
            "Recall1000": value,
            ...
        }
    }
    """
    
    print(f"Running Pyserini evaluation on {run_file}...")
    
    # Build command with all metrics
    cmd = [
        sys.executable, '-m', 'pyserini.eval.trec_eval',
        '-c',  # graded relevance
        '-q',  # per-query output
        '-m', 'recip_rank',
        '-m', f'map_cut.{cutoff1}',
        '-m', f'map_cut.{cutoff2}',
        # '-m', f'dcg_cut.{cutoff1}',
        '-m', 'map',  # mAP (no cutoff = evaluated at 1000 by default)
        '-m', f'ndcg_cut.{cutoff1}',
        '-m', f'ndcg_cut.{cutoff2}',
        '-m', f'recall.{recall_cutoff}',
    ]

    if is_beir_path(run_file, output_json, collection):
        print("Detected BEIR dataset path; omitting trec_eval -l threshold.")
    else:
        cmd.extend(['-l', str(rel_level)])

    cmd.extend([collection, run_file])
    
        
    # Run pyserini
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error running pyserini: {result.stderr}")
        return None
    
    # Parse output into nested structure
    results = {}
    
    for line in result.stdout.strip().split('\n'):
        parts = line.split('\t')
        if len(parts) < 3:
            continue
            
        metric_name = parts[0].strip()
        qid = parts[1].strip()
        value = parts[2].strip()
        
        # Skip aggregate "all" line
        if qid == "all":
            continue
        
        # Initialize query if not exists
        if qid not in results:
            results[qid] = {
                f"RR{cutoff1}": None,
                f"AP{cutoff1}": None,
                f"RR{cutoff2}": None,
                f"AP{cutoff2}": None,
                f"nDCG{cutoff1}": None,
                f"DCG{cutoff1}": None,
                f"nDCG{cutoff2}": None,
                f"Recall{recall_cutoff}": None,
                "mAP": None,  # mAP@1000
                f"LIWC{cutoff1}": None,
                f"LIWC{cutoff2}": None
            }
        
        # Map pyserini metric names to your format
        try:
            val = float(value)
        except ValueError:
            val = None
        
        # Map metrics
        if metric_name == 'recip_rank':
            # RR is same for both cutoffs (first relevant doc position)
            results[qid][f"RR{cutoff1}"] = val
            results[qid][f"RR{cutoff2}"] = val
        elif metric_name == f'map_cut_{cutoff1}':
            results[qid][f"AP{cutoff1}"] = val
        elif metric_name == f'map_cut_{cutoff2}':
            results[qid][f"AP{cutoff2}"] = val
        elif metric_name == 'map':
            results[qid]["mAP"] = val  # mAP@1000
        elif metric_name == f'ndcg_cut_{cutoff1}':
            results[qid][f"nDCG{cutoff1}"] = val
        elif metric_name == f'dcg_cut_{cutoff1}':
            results[qid][f"DCG{cutoff1}"] = val
        elif metric_name == f'ndcg_cut_{cutoff2}':
            results[qid][f"nDCG{cutoff2}"] = val
        elif metric_name == f'recall_{recall_cutoff}':
            results[qid][f"Recall{recall_cutoff}"] = val


    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Saved {len(results)} queries to {output_json}")
    
    # Print aggregate stats
    if results:
        # Calculate averages for all metrics
        metrics_to_average = [
            (f"nDCG{cutoff1}", f"nDCG@{cutoff1}"),
            (f"nDCG{cutoff2}", f"nDCG@{cutoff2}"),
            (f"Recall{recall_cutoff}", f"Recall@{recall_cutoff}"),
            ("mAP", "mAP@1000"),
        ]
        
        print(f"\nAggregate Results:")
        for metric_key, display_name in metrics_to_average:
            values = [q[metric_key] for q in results.values() if q[metric_key] is not None]
            if values:
                avg = sum(values) / len(values)
                print(f"  {display_name}: {avg:.5f}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Run Pyserini and save in custom JSON format')
    parser.add_argument('-runs', type=str, required=True, help='Path to run file')
    parser.add_argument('-output', type=str, required=True, help='Output JSON file')
    parser.add_argument('-collection', type=str, default='dl20-passage', 
                        help='Collection name for pyserini (e.g., dl19-passage, dl20-passage)')
    parser.add_argument('-cutoff1', type=int, default=10, help='First cutoff (default: 10)')
    parser.add_argument('-cutoff2', type=int, default=20, help='Second cutoff (default: 20)')
    parser.add_argument('-recall_cutoff', type=int, default=1000, help='Recall cutoff (default: 100)')
    parser.add_argument('-rel_level', type=int, default=2, 
                        help='Minimum relevance grade counted as relevant (default: 2)')
    
    args = parser.parse_args()
    
    run_pyserini_to_json(
        run_file=args.runs,
        output_json=args.output,
        collection=args.collection,
        cutoff1=args.cutoff1,
        cutoff2=args.cutoff2,
        recall_cutoff=args.recall_cutoff,
        rel_level=args.rel_level
    )

if __name__ == "__main__":
    main()
