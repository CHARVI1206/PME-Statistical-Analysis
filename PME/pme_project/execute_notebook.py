import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use('Agg')

nb_path = Path('notebooks/pme_complete_project_notebook.ipynb')
if not nb_path.exists():
    raise FileNotFoundError(nb_path)

nb = json.loads(nb_path.read_text(encoding='utf-8'))
ns = {'__name__': '__main__', '__file__': str(nb_path)}
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    code = ''.join(cell['source'])
    print(f'=== CELL {idx+1} ===')
    try:
        exec(code, ns)
    except Exception as e:
        print('ERROR in cell', idx+1, type(e).__name__, e)
        sys.exit(1)

print('Notebook executed successfully')
