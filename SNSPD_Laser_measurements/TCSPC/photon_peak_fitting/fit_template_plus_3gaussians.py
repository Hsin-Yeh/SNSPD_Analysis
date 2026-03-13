#!/usr/bin/env python3
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).parent / 'channel_specific' / '2-7' / 'fit_template_plus_3gaussians.py'), run_name='__main__')
