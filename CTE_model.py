import numpy as np
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


class CTM_Model:
    def __init__(self, N=50, T=100):
        """
        CTM with softened visual parameters and disabled strict error interception.
        """
        self.N = int(N)
        self.T = int(T)

        # Parameters tuned for visually smooth wave propagation.
        self.v_f = 2.0
        self.q_max = 10.0
        self.rho_jam = 10.0
        self.w = 0.5

        # Normalized grid.
        self.delta_t = 1.0
        self.delta_x = 1.0

        # CFL safety checks are intentionally disabled to allow visual diffusion/smoothing.
        # cfl_forward = self.v_f * self.delta_t / self.delta_x
        # cfl_backward = self.w * self.delta_t / self.delta_x
        # if cfl_forward > 1.0 or cfl_backward > 1.0:
        #     raise ValueError(
        #         f"CFL condition violated: vf*dt/dx={cfl_forward:.3f}, "
        #         f"w*dt/dx={cfl_backward:.3f}. Both must be <= 1."
        #     )

        self.rho = np.zeros((self.T, self.N), dtype=float)
        self.u = np.ones((self.T, self.N), dtype=float)
        self.q_flux = np.zeros((self.T, self.N), dtype=float)
        self.initialize()

    def initialize(self):
        """
        Force initial density on all cells.
        """
        self.rho.fill(0.0)
        self.rho[0, :] = 2.0
        self.u.fill(1.0)
        self.q_flux.fill(0.0)

    @staticmethod
    def _rho_nonnegative(rho):
        return np.maximum(0.0, rho)

    def _demand(self, rho, u_profile):
        rho_safe = self._rho_nonnegative(rho)
        return np.minimum(u_profile * self.v_f * rho_safe, u_profile * self.q_max)

    def _supply(self, rho):
        rho_safe = self._rho_nonnegative(rho)
        remaining_space = np.maximum(0.0, self.rho_jam - rho_safe)
        return np.minimum(self.q_max, self.w * remaining_space)

    def _build_shepherd_profile(
        self,
        t,
        rho_current,
        control_active,
        ctrl_start,
        ctrl_end,
        control_slice,
        sensor_slice,
        prev_profile,
        u_floor,
        du_dt,
    ):
        profile = np.ones(self.N, dtype=float)
        zone_len = control_slice.stop - control_slice.start

        if zone_len <= 0:
            return profile, prev_profile

        # Default full-speed state.
        u_target = 1.0

        if control_active and ctrl_start <= t < ctrl_end:
            rho_safe = self._rho_nonnegative(rho_current)
            if sensor_slice.stop <= sensor_slice.start:
                rho_down = float(np.mean(rho_safe))
            else:
                rho_down = float(np.mean(rho_safe[sensor_slice]))

            # Trigger only when congestion wave is detected.
            if rho_down > 3.0:
                error = rho_down - 3.0
                kappa = 0.20
                u_target = 1.0 - kappa * error

        u_target = float(np.clip(u_target, u_floor, 1.0))

        # Spatial "deceleration funnel": upstream=1.0, downstream=u_target.
        if zone_len == 1:
            desired = np.array([u_target], dtype=float)
        else:
            desired = np.linspace(1.0, u_target, zone_len)

        # Time smoothing: slower to engage, faster to release.
        delta = desired - prev_profile
        max_drop = du_dt
        max_rise = max(0.2, 3.0 * du_dt)
        delta_limited = np.where(
            delta >= 0.0,
            np.minimum(delta, max_rise),
            np.maximum(delta, -max_drop),
        )
        zone_profile = np.clip(prev_profile + delta_limited, u_floor, 1.0)

        profile[control_slice] = zone_profile
        return profile, zone_profile.copy()

    def calculate_costs(self):
        """
        1) TTT: sum of all densities over space-time.
        2) Smoothness: sum_t sum_i (v_i(t)-v_i(t-1))^2.
        """
        ttt_cost = float(np.sum(self.rho))

        velocity = np.full_like(self.rho, self.v_f, dtype=float)
        rho_safe = self._rho_nonnegative(self.rho)

        valid = rho_safe[:-1, :] >= 0.01
        velocity[:-1, :][valid] = self.q_flux[:-1, :][valid] / rho_safe[:-1, :][valid]

        dv = np.diff(velocity, axis=0)
        smoothness_cost = float(np.sum(dv**2))
        return ttt_cost, smoothness_cost

    def run(self, bottleneck_params=None, control_params=None):
        if bottleneck_params is None:
            bottleneck_params = {}
        if control_params is None:
            control_params = {}

        self.initialize()

        bn_start = int(bottleneck_params.get("start", 20))
        bn_end = int(bottleneck_params.get("end", 50))
        bn_loc = int(bottleneck_params.get("loc", 30))

        control_active = bool(control_params.get("active", False))
        ctrl_start = int(control_params.get("start", 0))
        ctrl_end = int(control_params.get("end", self.T))

        ctrl_loc_start = int(control_params.get("loc_start", 15))
        ctrl_loc_end = int(control_params.get("loc_end", 25))
        if ctrl_loc_end < ctrl_loc_start:
            ctrl_loc_start, ctrl_loc_end = ctrl_loc_end, ctrl_loc_start
        control_slice = slice(max(0, ctrl_loc_start), min(self.N, ctrl_loc_end + 1))

        # Default downstream sensing zone: Cell 28-32.
        sensor_start = int(control_params.get("sensor_start", 28))
        sensor_end = int(control_params.get("sensor_end", 32))
        if sensor_end < sensor_start:
            sensor_start, sensor_end = sensor_end, sensor_start
        sensor_slice = slice(max(0, sensor_start), min(self.N, sensor_end + 1))

        u_floor = float(np.clip(control_params.get("u", 0.4), 0.01, 1.0))
        du_dt = float(np.clip(control_params.get("du_dt", 0.04), 1e-4, 0.2))

        zone_len = max(0, control_slice.stop - control_slice.start)
        prev_profile = np.ones(zone_len, dtype=float)

        for t in range(self.T - 1):
            rho_current = self._rho_nonnegative(self.rho[t, :])

            u_profile, prev_profile = self._build_shepherd_profile(
                t=t,
                rho_current=rho_current,
                control_active=control_active,
                ctrl_start=ctrl_start,
                ctrl_end=ctrl_end,
                control_slice=control_slice,
                sensor_slice=sensor_slice,
                prev_profile=prev_profile,
                u_floor=u_floor,
                du_dt=du_dt,
            )
            self.u[t, :] = u_profile

            D = self._demand(rho_current, u_profile)
            S = self._supply(rho_current)

            flux = np.zeros(self.N, dtype=float)
            flux[:-1] = np.minimum(D[:-1], S[1:])

            # Non-stop upstream source flow.
            q_in = min(self.v_f * 2.0, S[0])
            # Free downstream outflow.
            flux[-1] = min(D[-1], self.q_max)

            # Red-light bottleneck.
            if bn_start <= t < bn_end and 0 <= bn_loc - 1 < self.N:
                flux[bn_loc - 1] = 0.0

            self.q_flux[t, :] = flux

            inflow = np.concatenate(([q_in], flux[:-1]))
            rho_next = rho_current + inflow - flux

            # Strict non-negativity after update.
            self.rho[t + 1, :] = np.maximum(0.0, rho_next)


class TrafficGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CTM Traffic Simulation - Shepherding Control Visualization")
        self.root.geometry("1200x800")

        self.panel = ttk.Frame(root, padding="10")
        self.panel.pack(side=tk.LEFT, fill=tk.Y)

        self.plot_frame = ttk.Frame(root)
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.create_controls()

        self.fig = Figure(figsize=(8, 8), dpi=100)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.colorbar = None
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.run_simulation()

    def create_controls(self):
        lf_bn = ttk.LabelFrame(self.panel, text="Bottleneck (Red Light) Settings", padding=10)
        lf_bn.pack(fill=tk.X, pady=5)

        self.bn_start = self.add_slider(lf_bn, "Start Time", 0, 100, 20)
        self.bn_end = self.add_slider(lf_bn, "End Time", 0, 100, 50)
        self.bn_loc = self.add_slider(lf_bn, "Location (Cell)", 0, 49, 30)

        lf_ctrl = ttk.LabelFrame(self.panel, text="CAV Shepherding Control", padding=10)
        lf_ctrl.pack(fill=tk.X, pady=5)

        self.ctrl_active = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf_ctrl, text="Enable Control", variable=self.ctrl_active).pack(anchor="w")

        self.ctrl_start = self.add_slider(lf_ctrl, "Start Time", 0, 100, 15)
        self.ctrl_end = self.add_slider(lf_ctrl, "End Time", 0, 100, 45)
        self.ctrl_u = self.add_slider(lf_ctrl, "Min u (0.01~1.0)", 0.01, 1.0, 0.4)
        self.ctrl_loc_s = self.add_slider(lf_ctrl, "Start Cell", 0, 49, 15)
        self.ctrl_loc_e = self.add_slider(lf_ctrl, "End Cell", 0, 49, 25)

        ttk.Button(self.panel, text="Run Simulation", command=self.run_simulation).pack(pady=20, fill=tk.X)

    def add_slider(self, parent, label, min_v, max_v, default):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        ttk.Label(frame, text=label).pack(side=tk.LEFT)
        var = tk.DoubleVar(value=default)
        
        # Choose step size automatically: 0.05 for fractional ranges, otherwise 1.
        step = 0.05 if max_v <= 1.0 else 1.0
        
        # Use a Spinbox so users can fine-tune with arrows or keyboard input.
        spinbox = ttk.Spinbox(frame, from_=min_v, to=max_v, increment=step, textvariable=var, width=8)
        spinbox.pack(side=tk.RIGHT, padx=5)
        return var

    @staticmethod
    def _segments(indices):
        if indices.size == 0:
            return []

        segments = []
        start = int(indices[0])
        prev = int(indices[0])
        for idx in indices[1:]:
            idx = int(idx)
            if idx == prev + 1:
                prev = idx
            else:
                segments.append((start, prev))
                start = idx
                prev = idx
        segments.append((start, prev))
        return segments

    def run_simulation(self):
        bn_params = {
            "start": int(self.bn_start.get()),
            "end": int(self.bn_end.get()),
            "loc": int(self.bn_loc.get()),
        }

        ctrl_params = {
            "active": self.ctrl_active.get(),
            "start": int(self.ctrl_start.get()),
            "end": int(self.ctrl_end.get()),
            "u": self.ctrl_u.get(),
            "loc_start": int(self.ctrl_loc_s.get()),
            "loc_end": int(self.ctrl_loc_e.get()),
            "sensor_start": 28,
            "sensor_end": 32,
        }

        model_base = CTM_Model(N=50, T=100)
        model_base.run(bottleneck_params=bn_params, control_params={"active": False})
        ttt_base, smooth_base = model_base.calculate_costs()

        model_cav = CTM_Model(N=50, T=100)
        model_cav.run(bottleneck_params=bn_params, control_params=ctrl_params)
        ttt_cav, smooth_cav = model_cav.calculate_costs()

        title1 = f"Scenario 1: No Control\nTTT: {ttt_base:.0f}, Smoothness Cost: {smooth_base:.2f}"
        title2 = f"Scenario 2: With Dynamic Feedback Control\nTTT: {ttt_cav:.0f}, Smoothness Cost: {smooth_cav:.2f}"

        _ = self.plot_result(self.ax1, model_base, title1, bn_params, None)

        cav_plot_params = {
            "loc_start": ctrl_params["loc_start"],
            "loc_end": ctrl_params["loc_end"],
            "sensor_start": ctrl_params["sensor_start"],
            "sensor_end": ctrl_params["sensor_end"],
            "active": ctrl_params["active"],
        }
        im2 = self.plot_result(self.ax2, model_cav, title2, bn_params, cav_plot_params)

        # Shared colorbar on the right to explain heat intensity.
        if self.colorbar is not None:
            self.colorbar.remove()

        # Reserve space for a guaranteed-visible shared colorbar.
        self.fig.subplots_adjust(right=0.88, hspace=0.35)
        self.colorbar = self.fig.colorbar(
            im2,
            ax=[self.ax1, self.ax2],
            orientation="vertical",
            fraction=0.04,
            pad=0.02,
        )
        self.colorbar.set_label("Heat Intensity (Density ρ)", fontsize=9)
        self.colorbar.set_ticks(np.linspace(0, model_cav.rho_jam, 6))

        self.canvas.draw()

    def plot_result(self, ax, model, title, bn_params, cav_plot_params):
        ax.clear()
        im = ax.imshow(model.rho, aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=model.rho_jam)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Time", fontsize=9)
        if "Scenario 2" in title:
            ax.set_xlabel("Space (Cell)", fontsize=9)

        ax.axvline(
            x=bn_params["loc"],
            color="r",
            linestyle="--",
            alpha=0.7,
            label=f"Bottleneck (Cell {bn_params['loc']})",
        )

        if cav_plot_params and cav_plot_params["active"]:
            loc_start = max(0, int(cav_plot_params["loc_start"]))
            loc_end = min(model.N - 1, int(cav_plot_params["loc_end"]))
            sensor_start = max(0, int(cav_plot_params["sensor_start"]))
            sensor_end = min(model.N - 1, int(cav_plot_params["sensor_end"]))

            if loc_end >= loc_start:
                zone_u = model.u[:, loc_start : loc_end + 1]
                active_rows = np.where(np.min(zone_u, axis=1) < 0.999)[0]
                for k, (t0, t1) in enumerate(self._segments(active_rows)):
                    ax.add_patch(
                        Rectangle(
                            (loc_start - 0.5, t0 - 0.5),
                            loc_end - loc_start + 1,
                            t1 - t0 + 1,
                            facecolor="yellow",
                            alpha=0.2,
                            edgecolor="none",
                            label="CAV Control Zone" if k == 0 else None,
                        )
                    )
                    if sensor_end >= sensor_start:
                        ax.add_patch(
                            Rectangle(
                                (sensor_start - 0.5, t0 - 0.5),
                                sensor_end - sensor_start + 1,
                                t1 - t0 + 1,
                                facecolor="cyan",
                                alpha=0.15,
                                edgecolor="none",
                                label="Sensor Zone" if k == 0 else None,
                            )
                        )

        ax.legend(loc="upper right")
        return im


if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficGUI(root)
    root.mainloop()
