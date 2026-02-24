# IR Analysis

Loading, processing, and analysis of infrared (IR) thermal imaging data exported from IRBIS3 systems in ASCII (.asc) format.

---

## IR_Analysis_Notebook.ipynb

An exploratory notebook for processing IR thermal frames. Steps through data loading, raw thermal visualization, horizontal line scanning, left/right mean temperature comparison, hotspot centroid detection, gradient magnitude mapping, and radial temperature profile analysis with inline plots at each stage.

## IRAnalyzer.py

A production-ready OOP refactor of the notebook. Encapsulates the full analysis pipeline — ASCII parsing, temperature matrix extraction, hotspot detection, gradient computation, and radial profiling — into a single `IRAnalyzer` class. Designed for reproducible, scriptable analysis with methods for displaying and saving figures. The full pipeline can be executed in a single `run()` call.

```python
from IRAnalyzer import IRAnalyzer

analyzer = IRAnalyzer("TTV_First_Power_0005.asc")
analyzer.run()

# Or call steps individually
analyzer.load_data()
analyzer.find_hotspot(threshold=10)
analyzer.compute_gradient()
analyzer.save_gradient("gradient_magnitude.png", dpi=150)
```

## Output

`gradient_magnitude.png` — Gradient magnitude map (|∇T|) of the thermal frame. Highlights thermal boundaries and underlying heat sink structures within the imaged device.
