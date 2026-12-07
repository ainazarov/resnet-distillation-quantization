"""Package verified photo references and immutable experiment metrics for Food Lens."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    source = ROOT / 'android/app/src/hw2/assets/reference.json'
    reference = json.loads(source.read_text(encoding='utf-8-sig'))
    summary_path = ROOT / 'results/hw2/android/summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    metrics_path = ROOT / 'results/hw2/report_metrics.csv'
    rows = {row['model']: row for row in csv.DictReader(metrics_path.open(encoding='utf-8-sig'))}
    roles = {'teacher': 'main', 'resnet18_int8': 'precision'}
    models = {}
    for role, variant in roles.items():
        path = ROOT / f'android/app/src/{variant}/assets/models/{role}.pte'
        digest = sha(path)
        assert digest == reference['pte_sha256'][role] == rows[role]['pte_sha256'] == summary['models'][role]['pte_sha256']
        assert path.stat().st_size == int(rows[role]['export_bytes'])
        models[role] = {**rows[role], 'pte_sha256': digest}
    labels = (ROOT / 'android/app/src/main/assets/classes_food101.txt').read_text().splitlines()
    assert len(labels) == 101
    display_path = ROOT / 'android/app/src/demo/assets/classes_food101_ru.txt'
    display_labels = display_path.read_text(encoding='utf-8').splitlines()
    assert len(display_labels) == len(labels) and all(display_labels)
    photos = []
    for photo in reference['photos']:
        assert sha(ROOT/'android/app/src/main/assets'/photo['asset']) == photo['sha256']
        name = photo['id'].split('/')[0]
        photos.append({**{k: photo[k] for k in ['id','asset','sha256',*roles]}, 'class_name': name, 'label': labels.index(name)})
    assert len(photos) == len({p['class_name'] for p in photos}) == 101
    photos.sort(key=lambda p: p['class_name'])
    data = {'photos': photos, 'models': models, 'threads': 4, 'batch': 1,
            'accuracy_images': 25250, 'latency_requests_per_model': 303, 'memory_repeats': 3,
            'device': 'Galaxy S24+', 'display_labels_sha256': sha(display_path),
            'sources': {str(p.relative_to(ROOT)).replace('\\','/'): sha(p) for p in [source,summary_path,metrics_path]}}
    output = ROOT/'android/app/src/demo/assets/demo.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n',encoding='utf-8',newline='\n')
    print(output)

if __name__ == '__main__':
    main()
