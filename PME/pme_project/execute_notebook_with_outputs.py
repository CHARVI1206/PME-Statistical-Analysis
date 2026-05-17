import ast
import base64
import copy
import io
import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path('notebooks/pme_complete_project_notebook.ipynb')
OUTPUT_PATH = Path('notebooks/pme_complete_project_notebook_executed.ipynb')

with NOTEBOOK_PATH.open('r', encoding='utf-8') as f:
    nb = json.load(f)

executed_nb = copy.deepcopy(nb)

# Ensure root path is available for imports
root = Path('..').resolve()
sys.path.insert(0, str(root))

# Execution helpers

def render_value(value):
    data = {}
    if hasattr(value, 'to_html'):
        data['text/html'] = value.to_html()
    data['text/plain'] = repr(value)
    return data


def capture_figure(outputs):
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    img_data = base64.b64encode(buf.getvalue()).decode('ascii')
    outputs.append({
        'output_type': 'display_data',
        'data': {
            'image/png': img_data,
            'text/plain': '<Figure size {}x{} with 1 Axes>'.format(int(fig.get_size_inches()[0] * fig.dpi), int(fig.get_size_inches()[1] * fig.dpi))
        },
        'metadata': {}
    })


class ShowInterceptor:
    def __call__(self, *args, **kwargs):
        capture_figure(self.outputs)


# Execute code cells with stdout and display capture
namespace = {'__name__': '__main__', '__file__': str(NOTEBOOK_PATH)}
namespace['display'] = lambda value=None: None
for cell_index, cell in enumerate(nb['cells']):
    if cell.get('cell_type') != 'code':
        continue

    code = ''.join(cell.get('source', []))
    outputs = []
    stdout_buffer = io.StringIO()
    show_interceptor = ShowInterceptor()
    show_interceptor.outputs = outputs

    # Patch plt.show in namespace
    namespace['plt'] = plt
    namespace['plt'].show = show_interceptor

    try:
        parsed = ast.parse(code)
        if parsed.body and isinstance(parsed.body[-1], ast.Expr):
            last_expr = parsed.body[-1]
            body = parsed.body[:-1]
            exec_code = ast.Module(body=body, type_ignores=[])
            eval_code = ast.Expression(last_expr.value)
        else:
            exec_code = parsed
            eval_code = None

        compiled_exec = compile(exec_code, '<notebook>', 'exec')
        with redirect_stdout(stdout_buffer):
            exec(compiled_exec, namespace)
            result = None
            if eval_code is not None:
                compiled_eval = compile(eval_code, '<notebook>', 'eval')
                result = eval(compiled_eval, namespace)

        text_output = stdout_buffer.getvalue()
        if text_output:
            outputs.append({
                'output_type': 'stream',
                'name': 'stdout',
                'text': text_output
            })

        if eval_code is not None and result is not None:
            outputs.append({
                'output_type': 'execute_result',
                'execution_count': cell_index + 1,
                'data': render_value(result),
                'metadata': {}
            })

    except Exception:
        outputs.append({
            'output_type': 'error',
            'ename': sys.exc_info()[0].__name__,
            'evalue': str(sys.exc_info()[1]),
            'traceback': traceback.format_exc().splitlines()
        })

    executed_nb['cells'][cell_index]['outputs'] = outputs
    executed_nb['cells'][cell_index]['execution_count'] = cell_index + 1

with OUTPUT_PATH.open('w', encoding='utf-8') as f:
    json.dump(executed_nb, f, indent=1)

with NOTEBOOK_PATH.open('w', encoding='utf-8') as f:
    json.dump(executed_nb, f, indent=1)

print('Notebook executed and saved with outputs to:', NOTEBOOK_PATH)
print('Also wrote executed copy to:', OUTPUT_PATH)
