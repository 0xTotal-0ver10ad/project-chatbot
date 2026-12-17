"""Replace (or add) one notebook and rebuild the indexes.
Usage: python update_notebook.py NewFile.ipynb CanonicalName.ipynb
Example: python update_notebook.py Task4_G05_1.ipynb Task4_G05.ipynb"""
import shutil, sys
import ingest

new, canon = sys.argv[1], sys.argv[2]
shutil.copy(new, f"notebooks/{canon}")
ingest.main()
