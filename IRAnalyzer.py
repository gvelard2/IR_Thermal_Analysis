import os
import re
import numpy as np
import matplotlib.pyplot as plt


class IRAnalyzer:
    def __init__(self, file_path, crop_right=20):
        self.file_path = file_path
        self.crop_right = crop_right
        self.temp = None
        self.grad_mag = None
        self.mask = None
        self.cx = None
        self.cy = None

    # -------------------------------------------------------------------------
    # Data Loading
    # -------------------------------------------------------------------------

    def load_data(self):
        """Parse an IRBIS3 ASCII .asc file into a temperature matrix."""
        data_started = False
        rows = []

        with open(self.file_path, "r", encoding="cp1252", errors="ignore") as f:
            for line in f:
                line = line.strip()

                if not data_started:
                    if line.lower() == "[data]":
                        data_started = True
                    continue

                if not line:
                    continue

                line = line.replace(",", ".")
                line = re.sub(r"[^0-9.\-+eE ]", " ", line)

                parts = line.split()
                if not parts:
                    continue

                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    continue

        self.temp = np.array(rows, dtype=float)

        if self.crop_right > 0:
            self.temp = self.temp[:, :-self.crop_right]

        print("Temperature matrix shape:", self.temp.shape)
        return self

    # -------------------------------------------------------------------------
    # Analysis
    # -------------------------------------------------------------------------

    def compute_half_means(self):
        """Compute and print mean temperature of the left and right halves."""
        h, w = self.temp.shape
        left_mean = self.temp[:, :w // 2].mean()
        right_mean = self.temp[:, w // 2:].mean()
        print(f"Left mean:  {round(left_mean, 3)} °C")
        print(f"Right mean: {round(right_mean, 3)} °C")
        return self

    def find_hotspot(self, threshold=10):
        """Identify the hotspot centroid using a threshold above ambient temperature.

        Args:
            threshold: degrees above median (ambient) temperature to define the mask.
        """
        T_ambient = np.median(self.temp)
        self.mask = self.temp > (T_ambient + threshold)

        coords = np.column_stack(np.nonzero(self.mask))
        self.cy, self.cx = coords.mean(axis=0)
        print(f"Hotspot centroid (y, x): {round(self.cy, 3)}, {round(self.cx, 3)}")
        return self

    def compute_gradient(self):
        """Compute the gradient magnitude of the temperature map."""
        gy, gx = np.gradient(self.temp)
        self.grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        return self

    # -------------------------------------------------------------------------
    # Plotting
    # -------------------------------------------------------------------------

    def plot_thermal(self):
        """Plot the raw thermal image."""
        plt.figure(figsize=(12, 10))
        plt.imshow(self.temp, cmap="viridis")
        plt.colorbar(label="Temperature (°C)", shrink=0.5)
        plt.title("Thermal Frame (ASCII Export)")
        plt.axis("off")
        plt.show()

    def plot_line_scan(self, row=None):
        """Plot a horizontal line scan across the thermal image.

        Args:
            row: pixel row index to sample (default: middle row).
        """
        if row is None:
            row = self.temp.shape[0] // 2

        plt.figure(figsize=(8, 4))
        plt.plot(self.temp[row, :])
        plt.title(f"Line Scan (row {row})")
        plt.xlabel("Pixel index")
        plt.ylabel("Temperature (°C)")
        plt.grid(True)
        plt.show()

    def plot_hotspot_mask(self):
        """Plot the binary hotspot mask with the centroid marked."""
        plt.figure(figsize=(12, 10))
        plt.imshow(self.mask, cmap="viridis")
        plt.scatter(self.cx, self.cy, color="red", s=80, label="Centroid")
        plt.colorbar(label="Binary Mask", shrink=0.5)
        plt.title("Hotspot Mask")
        plt.legend()
        plt.show()

    def _build_gradient_figure(self):
        """Build and return the gradient magnitude figure."""
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(self.grad_mag, cmap="viridis")
        fig.colorbar(im, ax=ax, label="|∇T| (°C/pixel)", shrink=0.7)
        ax.set_title("Gradient Magnitude Map")
        ax.axis("off")
        plt.tight_layout()
        return fig

    def plot_gradient(self):
        """Display the gradient magnitude map."""
        fig = self._build_gradient_figure()
        plt.show()

    def save_gradient(self, filename="gradient_magnitude.png", dpi=150):
        """Save the gradient magnitude map to a .png in the script's directory.

        Args:
            filename: output file name (default: 'gradient_magnitude.png').
            dpi: image resolution (default: 150).
        """
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        fig = self._build_gradient_figure()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved gradient magnitude map to: {out_path}")

    def plot_radial_profile(self):
        """Plot the radial temperature profile centered on the hotspot centroid."""
        h, w = self.temp.shape
        y = np.arange(h)[:, None]
        x = np.arange(w)[None, :]
        r = np.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2)

        r_flat = r.ravel()
        t_flat = self.temp.ravel()
        bins = np.linspace(0, r_flat.max(), 50)
        digitized = np.digitize(r_flat, bins)

        radial_mean = np.array([t_flat[digitized == i].mean()
                                for i in range(1, len(bins))])
        r_centers = 0.5 * (bins[:-1] + bins[1:])

        plt.figure(figsize=(6, 5))
        plt.plot(r_centers, radial_mean)
        plt.xlabel("Radius (pixels)")
        plt.ylabel("Temperature (°C)")
        plt.title("Radial Temperature Profile")
        plt.grid(True)
        plt.show()

    # -------------------------------------------------------------------------
    # Full Pipeline
    # -------------------------------------------------------------------------

    def run(self):
        """Execute the full analysis pipeline and display all plots."""
        self.load_data()
        self.plot_thermal()
        self.plot_line_scan()
        self.compute_half_means()
        self.find_hotspot()
        self.plot_hotspot_mask()
        self.compute_gradient()
        self.plot_gradient()
        self.save_gradient("gradient_magnitude.png")
        self.plot_radial_profile()
        return self


if __name__ == "__main__":
    file_path = os.path.join(os.path.dirname(__file__), "TTV_First_Power_0005.asc")
    analyzer = IRAnalyzer(file_path)
    analyzer.run()
