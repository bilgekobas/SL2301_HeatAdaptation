"""Render current Quarto sources without local Jupyter sockets.

Run from the project directory with Quarto, nbformat and project analysis
packages on PATH/PYTHONPATH. Code is executed in-process, then Quarto renders
the executed notebooks without starting a Jupyter kernel. Notebooks are kept
as a record of the code and outputs used to produce the Word files.
"""
from pathlib import Path
import contextlib
import io
import subprocess
import tempfile
import nbformat

root = Path.cwd()
for stem in ('Manuscript', 'Supplement'):
    source = root / f'AC_FR_JoTB_{stem}.qmd'
    snapshot = root / f'AC_FR_JoTB_{stem.lower()}_executed.ipynb'
    with tempfile.TemporaryDirectory(prefix='acfr_quarto_') as temporary:
        converted = Path(temporary) / 'converted.ipynb'
        subprocess.run(['quarto', 'convert', str(source), '--output', str(converted)], check=True)
        notebook = nbformat.read(converted, as_version=4)
    namespace = {'__name__': '__main__'}
    counter = 0
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        counter += 1
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(cell.source, f'{source.name}:cell{counter}', 'exec'), namespace)
        cell.execution_count = counter
        cell.outputs = []
        if stdout.getvalue():
            cell.outputs.append(nbformat.v4.new_output('stream', name='stdout', text=stdout.getvalue()))
        if stderr.getvalue():
            cell.outputs.append(nbformat.v4.new_output('stream', name='stderr', text=stderr.getvalue()))
    if stem == 'Manuscript':
        assert set(namespace['result'].signal) == {'hr', 'lnrmssd', 'ankle', 'neck', 'sbp', 'dbp'}
    else:
        assert set(namespace['bp_results'].signal) == {'map_est', 'pp'}
    nbformat.write(notebook, snapshot)
    subprocess.run(['quarto', 'render', str(snapshot), '--to', 'docx', '--no-execute',
                    '--output', f'AC_FR_JoTB_{stem}.docx'], check=True, cwd=root)
