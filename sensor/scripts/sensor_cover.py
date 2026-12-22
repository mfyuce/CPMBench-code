"""
Ilan edilen algi bolgesi: bir nokta gonderenin hangi sensorunun gorus acisi ve menzili icinde? Yalniz numpy; alici tarafi (matching.py, plausibility.py,
gnn_models.py), saldirgan (sensor_lists.py) ve sizinti denetimi ayni tanimi kullanir.
"""
import math

import numpy as np

# Gorus alani kenarinda govdenin bir ucu yeter (gorunurluk kose noktalarindan): nokta yerine bu yaricapta daire (m, yaklasik yari boy).
# Kenardaki listenin ne siklikta gorulecegini yine durust gozlemler belirler.
BODY_M = {"vehicle": 2.2, "pedestrian": 0.3, "motorcycle": 1.1, "bicycle": 0.9}


def mask_of(ids):
    return sum(1 << i for i in set(ids))


class Coverage:
    """Ilan edilen sensorler (dict ya da SensorInfo). at(x, y): noktayi gorus acisi ve menzili icinde goren sensorlerin maskesi."""

    def __init__(self, sensors):
        g = lambda s, k: s.get(k) if isinstance(s, dict) else getattr(s, k)
        self.s = [(g(s, "sensorID"), g(s, "range_m"), g(s, "fov_start_deg"), g(s, "fov_end_deg"), g(s, "mount_x") or 0.0, g(s, "mount_y") or 0.0)
                  for s in sensors]
        self.hw = mask_of(s[0] for s in self.s)
        self.mount = {s[0]: (s[4], s[5]) for s in self.s}
        self.range_m = max(s[1] for s in self.s)

    def at(self, x, y, cls="vehicle"):
        m, b = 0, BODY_M.get(cls, 0.0)
        for i, rng, a0, a1, mx, my in self.s:
            dx, dy = x - mx, y - my
            d = math.hypot(dx, dy)
            if d > rng:
                continue
            if a0 is not None and d > b:
                e = math.degrees(math.asin(b / d))
                if (math.degrees(math.atan2(dy, dx)) - a0 + e) % 360 > (a1 - a0) % 360 + 2 * e:
                    continue
            m |= 1 << i
        return m

    def sees(self, xy, body=BODY_M["vehicle"]):
        """Noktalardan (n, 2) hangileri en az bir sensorun bolgesinde: at(...) != 0'in dizi hali. body: yaricap (m), tek sayi ya da (n,)."""
        xy, out = np.asarray(xy, float).reshape(-1, 2), np.zeros(len(xy), bool)
        for _, rng, a0, a1, mx, my in self.s:
            dx, dy = xy[:, 0] - mx, xy[:, 1] - my
            d = np.hypot(dx, dy)
            ok = d <= rng
            if a0 is not None:
                e = np.degrees(np.arcsin(np.minimum(1.0, body / np.maximum(d, 1e-9))))
                ok &= (d <= body) | ((np.degrees(np.arctan2(dy, dx)) - a0 + e) % 360 <= (a1 - a0) % 360 + 2 * e)
            out |= ok
        return out
