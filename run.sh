#!/bin/bash

# activate virtual environment
source venv/bin/activate

# run the python code, passing along any options
python3 audio_filtering.py "$@"
