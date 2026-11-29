"""The engine interface in use: idle, a full-throttle pull against a load, then lift off.

    uv run stage1_engine/scripts/run_engine.py

``Engine.step(throttle, boost, load_torque, dt)`` advances the coupled MuJoCo + thermodynamics
simulation and returns rpm and torque.  The load is a propeller-law brake, torque = k * rpm^2,
engaged after the idle phase.  Takes about two minutes: the full model runs at 0.04 x real time.
"""

from rx7_engine.engine import Engine

if __name__ == "__main__":
    eng = Engine()
    eng.reset(rpm=800.0, p_man=0.38e5)              # start near idle, manifold already pulled down
    dt = 0.02
    k_load = 250.0 / 6000.0**2                      # absorbs 250 Nm at 6000 rpm
    # (seconds, throttle, boost [Pa], brake engaged, label)
    schedule = [(1.0, 0.0, 0.0, False, "idle, no load"),
                (1.6, 1.0, 0.6e5, True, "full throttle, 0.6 bar boost"),
                (0.8, 0.0, 0.0, True, "lift off")]
    print(" time    rpm   brake torque   manifold   phase")
    for duration, throttle, boost, brake, name in schedule:
        for i in range(int(round(duration / dt))):
            out = eng.step(throttle, boost, k_load * eng.rpm**2 if brake else 0.0, dt)
            if i % 5 == 4:
                print(f"{eng.data.time:5.2f}  {out.rpm:6.0f}  {out.torque:9.1f} Nm  {out.p_manifold / 1e5:6.2f} bar   {name}")
