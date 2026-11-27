"""Hugging Face Spaces entry point. The training command remains `python run.py`."""

from braintumor.demo import build_demo

demo = build_demo()

if __name__ == "__main__":
    demo.launch()
