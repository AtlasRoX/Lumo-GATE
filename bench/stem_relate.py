"""STEM-Relate: pairs of engineering and science statements whose relation follows from how the pair was made.

Every base statement is rewritten by rules that keep the fact (another unit, another number format, rounding, a double
reversal) or break it (another value, another unit with the same number, a negation, an opposite word, exchanged sides),
or that change what is spoken of (another material, grade or condition). The set was written by the authors of the gate:
it checks that the stated behaviour is there, not how often such pairs occur. Real sentences: relation_revisions.py.
Statements 0-13 of each list were looked at during development; the others were written afterwards and only scored.
"""
import argparse, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
from lumo_gate.relation import relate

# statement with {v}; value; same value in other units or notations; a clearly different value; another subject (find, replace)
Q = [
 ("The yield strength of S355 steel is {v}.", "355 MPa", ["0.355 GPa", "355 N/mm^2", "3.55e8 Pa"], "480 MPa", ("S355", "S690")),
 ("The melting point of tungsten is {v}.", "3422 °C", ["3695 K", "6192 °F", "3,422 degrees Celsius"], "2900 °C", ("tungsten", "molybdenum")),
 ("The thermal conductivity of copper is {v}.", "400 W/(m·K)", ["400 W/mK", "0.4 kW/(m·K)", "4 W/(cm·K)"], "200 W/(m·K)", ("copper", "brass")),
 ("The density of titanium is {v}.", "4.51 g/cm3", ["4510 kg/m^3", "4.51 kg/L", "4,510 kg/m3"], "7.2 g/cm3", ("titanium", "zirconium")),
 ("The speed of sound in dry air is {v}.", "343 m/s", ["1235 km/h", "0.343 km/s", "343 metres per second"], "290 m/s", ("dry air", "helium")),
 ("The band gap of silicon is {v}.", "1.12 eV", ["1120 meV", "1.12 electronvolts", "1.794e-19 J"], "1.6 eV", ("silicon", "germanium")),
 ("The coating thickness of the turbine blade is {v}.", "5 mm", ["0.5 cm", "5000 µm", "5 millimetres"], "5 cm", ("turbine blade", "compressor disc")),
 ("The furnace runs at a temperature of {v}.", "1200 °C", ["1,200 degrees Celsius", "1473 K", "2192 °F"], "900 °C", ("furnace", "autoclave")),
 ("The electron density of the plasma reaches {v}.", "1.5e19 m^-3", ["1.5 x 10^19 m^-3", "1.5×10¹⁹ m⁻³", "1.5e13 cm^-3"], "4e19 m^-3", ("plasma", "beam")),
 ("The rated power of the pump is {v}.", "7.5 kW", ["7500 W", "10.06 hp", "7.5 kilowatts"], "11 kW", ("pump", "compressor")),
 ("The capacity of the battery pack is {v}.", "75 kWh", ["270 MJ", "75,000 Wh", "0.075 MWh"], "60 kWh", ("battery pack", "flywheel")),
 ("The wall thickness of the pipe is {v}.", "12.7 mm", ["0.5 inches", "1.27 cm", "0.0127 m"], "9.5 mm", ("pipe", "flange")),
 ("The half-life of the isotope is {v}.", "8 days", ["192 hours", "691200 s", "eight days"], "13 days", ("isotope", "isomer")),
 ("The operating pressure of the reactor vessel is {v}.", "15.5 MPa", ["155 bar", "15500 kPa", "2248 psi"], "7 MPa", ("reactor vessel", "steam drum")),
 ("The Young's modulus of the aluminium alloy 6061 is {v}.", "69 GPa", ["69000 MPa", "6.9e10 Pa", "10007 ksi"], "110 GPa", ("6061", "7075")),
 ("The Curie temperature of iron is {v}.", "770 °C", ["1043 K", "1418 °F", "770 degrees Celsius"], "358 °C", ("iron", "nickel")),
 ("The specific heat of liquid water is {v}.", "4.18 kJ/(kg·K)", ["4180 J/(kg·K)", "4.18 J/(g·K)", "4180 J kg^-1 K^-1"], "2.1 kJ/(kg·K)", ("liquid water", "ethanol")),
 ("The wavelength of the laser is {v}.", "532 nm", ["0.532 µm", "5320 Å", "532 nanometres"], "633 nm", ("laser", "lamp")),
 ("The clock frequency of the microcontroller is {v}.", "168 MHz", ["0.168 GHz", "168000 kHz", "168 megahertz"], "72 MHz", ("microcontroller", "bus")),
 ("The fracture toughness of the ceramic is measured in tests, and its hardness is {v}.", "18 GPa", ["18000 MPa", "1.8e10 Pa", "18 gigapascals"], "9 GPa", ("ceramic", "cermet")),
 ("The mass of the satellite is {v}.", "1200 kg", ["1.2 t", "2645.5 lb", "1,200 kilograms"], "800 kg", ("satellite", "booster")),
 ("The terminal voltage of the cell is {v}.", "3.7 V", ["3700 mV", "0.0037 kV", "3.7 volts"], "1.5 V", ("cell", "capacitor")),
 ("The flow velocity in the test section is {v}.", "20 m/s", ["72 km/h", "2000 cm/s", "44.7 mph"], "35 m/s", ("test section", "diffuser")),
 ("The capacitance of the filter is {v}.", "470 nF", ["0.47 µF", "4.7e-7 F", "470000 pF"], "220 nF", ("filter", "snubber")),
 ("The magnetic flux density in the bore is {v}.", "3 T", ["3000 mT", "3 tesla", "0.003 kT"], "7 T", ("bore", "yoke")),
 ("The volume of the tank is {v}.", "2.5 m^3", ["2500 L", "2500 litres", "2.5 cubic metres"], "4 m^3", ("tank", "sump")),
]
# statement; the same said otherwise; the opposite
N = [
 ("The alloy is resistant to corrosion in seawater.", "In seawater, the alloy is resistant to corrosion.", "The alloy is not resistant to corrosion in seawater."),
 ("Raising the temperature lowers the viscosity of the oil.", "Lowering the temperature raises the viscosity of the oil.", "Raising the temperature raises the viscosity of the oil."),
 ("The salt is insoluble in cold water.", "The salt is not soluble in cold water.", "The salt is soluble in cold water."),
 ("The reaction is exothermic at room temperature.", "At room temperature the reaction is exothermic.", "The reaction is endothermic at room temperature."),
 ("The polymer never melts below the glass transition.", "The polymer does not melt below the glass transition.", "The polymer melts below the glass transition."),
 ("Grain refinement increases the strength of the steel.", "The strength of the steel increases with grain refinement.", "Grain refinement decreases the strength of the steel."),
 ("The controller is stable for this gain.", "For this gain the controller is stable.", "The controller is unstable for this gain."),
 ("The catalyst accelerates the decomposition of ozone.", "The decomposition of ozone accelerates with the catalyst.", "The catalyst does not accelerate the decomposition of ozone."),
 ("The flow in the channel remains laminar.", "The flow remains laminar in the channel.", "The flow in the channel remains turbulent."),
 ("The specimen failed to meet the fatigue requirement.", "The specimen did not meet the fatigue requirement.", "The specimen met the fatigue requirement."),
 ("Graphene conducts heat better than copper.", "Compared with others, graphene conducts heat better than copper.", "Copper conducts heat better than graphene."),
 ("The drug inhibits the growth of the bacteria.", "The growth of the bacteria is inhibited by the drug.", "The drug promotes the growth of the bacteria."),
 ("The algorithm converges without preconditioning.", "Without preconditioning, the algorithm converges.", "The algorithm does not converge without preconditioning."),
 ("The bearing operates above its critical speed.", "The bearing is operated above its critical speed.", "The bearing operates below its critical speed."),
 ("Humidity reduces the adhesion of the coating.", "The adhesion of the coating is reduced by humidity.", "Humidity improves the adhesion of the coating."),
 ("The weld is free of cracks and was never repaired.", "The weld was never repaired and is free of cracks.", "The weld is free of cracks and was repaired."),
 ("The material is ductile at low temperature.", "At low temperature the material is ductile.", "The material is brittle at low temperature."),
 ("Ice is less dense than liquid water.", "Liquid water is more dense than ice.", "Liquid water is less dense than ice."),
 ("The process is reversible under vacuum.", "Under vacuum, the process is reversible.", "The process is irreversible under vacuum."),
 ("The sensor cannot detect methane.", "The sensor is unable to detect methane.", "The sensor can detect methane."),
 ("The membrane allows the diffusion of hydrogen.", "Diffusion of hydrogen is allowed by the membrane.", "The membrane prevents the diffusion of hydrogen."),
 ("The filter has a linear phase response.", "The phase response of the filter is linear.", "The filter has a nonlinear phase response."),
 ("The enzyme is active at neutral acidity.", "At neutral acidity the enzyme is active.", "The enzyme is inactive at neutral acidity."),
 ("The beam deflects upward under this load.", "Under this load the beam deflects upward.", "The beam does not deflect upward under this load."),
]
# two statements for different conditions
C = [("Water boils at 100 °C at 1 atm.", "Water boils at 120 °C at 2 atm."), ("The steel has a strength of 355 MPa for thicknesses up to 16 mm.", "The steel has a strength of 345 MPa for thicknesses up to 40 mm."),
 ("The viscosity of the oil is 80 mPa·s at 40 °C.", "The viscosity of the oil is 12 mPa·s at 100 °C."), ("The resistivity of the film is 2 Ω·m at 300 K.", "The resistivity of the film is 9 Ω·m at 77 K."),
 ("As of 2018, the plant has 4 turbines.", "As of 2022, the plant has 6 turbines."), ("The yield strength is 290 MPa after annealing.", "The yield strength is 520 MPa after quenching."),
 ("The cell delivers 3.0 Ah at 1 A.", "The cell delivers 2.4 Ah at 5 A."), ("The drag coefficient is 0.47 at 10 m/s.", "The drag coefficient is 0.2 at 60 m/s.")]

def pairs():
    out = []
    for n, (s, v, same, other, (x, y)) in enumerate(Q):
        a, part = s.format(v=v), "seen" if n < 14 else "unseen"
        for u in same: out.append((part, "other unit or notation", "same", a, s.format(v=u)))
        out.append((part, "other value", "conflict", a, s.format(v=other)))
        out.append((part, "other subject, same value", "new", a, a.replace(x, y)))
        out.append((part, "other subject, other value", "new", a, s.format(v=other).replace(x, y)))
        out.append((part, "number without its unit changed" if v.split()[0] != other.split()[0] else "same number, other unit", "conflict", a, s.format(v=other)))
    for n, (a, same, opp) in enumerate(N):
        part = "seen" if n < 14 else "unseen"
        out += [(part, "said otherwise", "same", a, same), (part, "opposite", "conflict", a, opp)]
    out += [("unseen" if n > 3 else "seen", "other condition", "new", a, b) for n, (a, b) in enumerate(C)]
    return list(dict.fromkeys((p, k, g, a, b) if k != "number without its unit changed" else (p, "other value", g, a, b) for p, k, g, a, b in out))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--errors", action="store_true"); ap = ap.parse_args(); ps = pairs()
    for name, fn in (("Lumo 0.1", lumo_v0.relate), ("Lumo 1.2", relate)):
        for part in ("seen", "unseen"):
            c = defaultdict(Counter)
            for p, k, g, a, b in ps:
                if p == part: c[k][("right" if (r := fn(a, b)) == g else "abstained" if r == "new" else "wrong")] += 1
            tot = sum(c.values(), Counter()); n = sum(tot.values())
            print(f"{name} {part}: right {tot['right']}/{n} = {tot['right']/n:.3f}, wrong {tot['wrong']}, abstained {tot['abstained']} |", {k: f"{v['right']}/{sum(v.values())}" for k, v in c.items()})
    if ap.errors:
        for p, k, g, a, b in ps:
            if p == "seen" and relate(a, b) != g: print(k, "|", g, "->", relate(a, b), "|", a, "|", b)
