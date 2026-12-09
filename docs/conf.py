"""Configurazione di Sphinx per la documentazione del progetto CMEPDA."""

import os
import sys

# Aggiunge src/ al path per permettere a Sphinx di importare cmepda
sys.path.insert(0, os.path.abspath("../src"))

project = "CMEPDA Project"
copyright = "2026, Alessia Benesperi, Ettore Ulivieri"
author = "Alessia Benesperi, Ettore Ulivieri"

extensions = [
    "sphinx.ext.autodoc",    # Estrae automaticamente le docstring dai moduli Python
    "sphinx.ext.napoleon",   # Supporta docstring in stile Google (Args, Returns, Raises)
    "sphinx.ext.viewcode",   # Aggiunge il link [source] per vedere il codice sorgente
    "sphinx.ext.mathjax",    # Renderizza le formule matematiche LaTeX
]

# Evita errori di importazione durante la build dei docs su ambienti senza GPU
autodoc_mock_imports = ["pycuda"]

templates_path = ["_templates"]
html_static_path = ["_static"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "alabaster"
