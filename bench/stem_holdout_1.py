"""STEM-Holdout 1: a second set of statement pairs, written after the rules of Lumo 1.0 were frozen and committed before it
was scored for the first time. Same construction as stem_relate.py, other statements, other units, freer paraphrases."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

# base statement; the same fact; a contradiction; a statement about something else
QUANTITIES = [
 ("The compressor delivers air at a pressure of 8 bar.", ["The compressor delivers air at a pressure of 800 kPa.", "Air is delivered by the compressor at a pressure of 0.8 MPa."], "The compressor delivers air at a pressure of 8 kPa.", "The turbine delivers air at a pressure of 8 bar."),
 ("The coefficient of thermal expansion of invar is 1.2e-6 1/K.", ["The coefficient of thermal expansion of invar is 1.2 × 10^-6 K^-1.", "Invar has a coefficient of thermal expansion of 1.2 ppm/K."], "The coefficient of thermal expansion of invar is 1.2e-5 1/K.", "The coefficient of thermal expansion of aluminium is 23e-6 1/K."),
 ("The pump raises the water by 30 m.", ["The pump raises the water by 98.4 ft.", "The water is raised by 30 metres by the pump."], "The pump raises the water by 45 m.", "The screw raises the water by 30 m."),
 ("The motor turns at 1500 rpm under full load.", ["The motor turns at 25 Hz under full load.", "Under full load the motor turns at 1500 revolutions per minute."], "The motor turns at 3000 rpm under full load.", "The fan turns at 1500 rpm under full load."),
 ("The half-life of iodine-131 is 8.02 days.", ["The half-life of iodine-131 is 192.5 hours.", "Iodine-131 has a half-life of about 8 days."], "The half-life of iodine-131 is 60 days.", "The half-life of iodine-125 is 59.4 days."),
 ("Between 20 and 25 percent of the energy is lost as heat.", ["20-25 % of the energy is lost as heat.", "About 22 % of the energy is lost as heat."], "Between 40 and 50 percent of the energy is lost as heat.", "Between 20 and 25 percent of the energy is lost as sound."),
 ("The wavelength of the laser is 1064 nm.", ["The wavelength of the laser is 1.064 µm.", "The laser has a wavelength of 1064 nanometres."], "The wavelength of the laser is 532 nm.", "The wavelength of the pump diode is 808 nm."),
 ("The Reynolds number of the flow is 2.3e5.", ["The Reynolds number of the flow is 230,000.", "The flow has a Reynolds number of 2.3 × 10^5."], "The Reynolds number of the flow is 2.3e3.", "The Mach number of the flow is 0.3."),
 ("The specific heat capacity of water is 4.18 kJ/(kg·K).", ["The specific heat capacity of water is 4180 J/(kg·K).", "The specific heat capacity of water is 4180 J kg^-1 K^-1."], "The specific heat capacity of water is 2.1 kJ/(kg·K).", "The specific heat capacity of ethanol is 2.44 kJ/(kg·K)."),
 ("The crack grew by 0.2 mm in 1000 cycles.", ["The crack grew by 200 µm in 1000 cycles.", "In 1000 cycles the crack grew by 0.2 mm."], "The crack grew by 2 mm in 1000 cycles.", "The dent grew by 0.2 mm in 1000 cycles."),
 ("The battery stores 75 kWh of energy.", ["The battery stores 270 MJ of energy.", "The battery stores 75,000 Wh of energy."], "The battery stores 60 kWh of energy.", "The flywheel stores 75 kWh of energy."),
 ("The refractive index of diamond is 2.42.", ["The refractive index of diamond is 2.417.", "Diamond has a refractive index of 2.42."], "The refractive index of diamond is 1.52.", "The refractive index of glass is 1.52."),
 ("The torque of the bolt must not exceed 90 N·m.", ["The torque of the bolt must not exceed 0.09 kN·m.", "The torque of the bolt must not be more than 90 N·m."], "The torque of the bolt must not exceed 140 N·m.", "The torque of the nut must not exceed 90 N·m."),
 ("The clinical trial enrolled 412 patients.", ["The clinical trial enrolled 412 people.", "412 patients were enrolled in the clinical trial."], "The clinical trial enrolled 142 patients.", "The clinical trial enrolled 412 nurses."),
 ("The sample was heated to 850 °C.", ["The sample was heated to 1123 K.", "The sample was heated to 1562 °F."], "The sample was heated to 650 °C.", "The substrate was heated to 850 °C."),
 ("The gain of the amplifier is 40 dB.", ["The gain of the amplifier is 40 decibels.", "The amplifier has a gain of 40 dB."], "The gain of the amplifier is 20 dB.", "The noise figure of the amplifier is 3 dB."),
]
QUALITIES = [
 ("The coating prevents oxidation of the blade.", ["Oxidation of the blade is prevented by the coating."], "The coating does not prevent oxidation of the blade.", "The coating prevents erosion of the blade."),
 ("Copper is a better electrical conductor than iron.", ["Iron is a worse electrical conductor than copper."], "Iron is a better electrical conductor than copper.", "Copper is a better electrical conductor than zinc."),
 ("The vaccine reduced the number of severe cases.", ["The number of severe cases was reduced by the vaccine."], "The vaccine increased the number of severe cases.", "The vaccine reduced the number of mild cases."),
 ("The crystal is transparent to infrared light.", ["The crystal is not opaque to infrared light."], "The crystal is opaque to infrared light.", "The crystal is transparent to ultraviolet light."),
 ("Quicksort is not a stable sorting algorithm.", ["Quicksort is an unstable sorting algorithm."], "Quicksort is a stable sorting algorithm.", "Mergesort is a stable sorting algorithm."),
 ("The voltage leads the current in an inductor.", ["In an inductor the voltage leads the current."], "The voltage lags the current in an inductor.", "The voltage leads the current in the motor winding."),
 ("The beam failed in shear before it failed in bending.", ["Before it failed in bending, the beam failed in shear."], "The beam failed in bending before it failed in shear.", "The column failed by buckling before it failed in bending."),
 ("Helium does not solidify at atmospheric pressure.", ["At atmospheric pressure helium does not solidify."], "Helium solidifies at atmospheric pressure.", "Nitrogen solidifies at atmospheric pressure."),
 ("The bacteria are sensitive to penicillin.", ["The bacteria are not resistant to penicillin."], "The bacteria are resistant to penicillin.", "The bacteria are sensitive to streptomycin."),
 ("The filter attenuates frequencies above the cutoff.", ["Frequencies above the cutoff are attenuated by the filter."], "The filter attenuates frequencies below the cutoff.", "The amplifier distorts frequencies above the cutoff."),
 ("The reaction rate depends on the concentration of the acid.", ["The rate of the reaction depends on the acid concentration."], "The reaction rate does not depend on the concentration of the acid.", "The reaction rate depends on the concentration of the enzyme."),
 ("The dam was closed after the earthquake.", ["After the earthquake the dam was closed."], "The dam was opened after the earthquake.", "The bridge was closed after the earthquake."),
 ("Nickel improves the toughness of the weld.", ["The toughness of the weld is improved by nickel."], "Nickel impairs the toughness of the weld.", "Sulphur impairs the toughness of the weld."),
 ("The signal is stronger at night than during the day.", ["The signal is weaker during the day than at night."], "The signal is weaker at night than during the day.", "The noise is stronger at night than during the day."),
 ("The proof does not require the axiom of choice.", ["The axiom of choice is not required for the proof."], "The proof requires the axiom of choice.", "The proof does not require the continuum hypothesis."),
 ("The soil under the foundation is saturated with water.", ["Under the foundation, the soil is saturated with water."], "The soil under the foundation is not saturated with water.", "The soil under the road is saturated with water."),
]

def pairs():
    for kind, items in (("quantity", QUANTITIES), ("quality", QUALITIES)):
        for a, same, conflict, other in items:
            for s in same: yield kind + ", same fact", "same", a, s
            yield kind + ", contradiction", "conflict", a, conflict
            yield kind + ", other subject", "new", a, other

def main(pairs):
    import lumo_v0
    from lumo_gate.relation import relate
    methods = {"Lumo 0.1": lumo_v0.relate, "Lumo 1.4": relate}
    if "--nli" in sys.argv:
        import neural
        from transformers import AutoModelForSequenceClassification
        ps = list(pairs()); said = dict(zip([p[2:] for p in ps], neural.nli(*neural.load(neural.NLI, AutoModelForSequenceClassification), [p[2:] for p in ps])))
        methods["NLI"] = lambda a, b: said[a, b]
    for name, fn in methods.items():
        c = defaultdict(Counter)
        for kind, gold, a, b in pairs():
            r = fn(a, b); c[kind]["right" if r == gold else "abstained" if r == "new" else "wrong"] += 1
            if "--errors" in sys.argv and r != gold: print("  ", name, "|", gold, "->", r, "|", a, "|", b)
        t = sum(c.values(), Counter()); n = sum(t.values())
        print(f"{name}: right {t['right']}/{n} = {t['right'] / n:.3f}, wrong {t['wrong']}, abstained {t['abstained']} |", {k: f"{v['right']}/{sum(v.values())}" for k, v in c.items()})

if __name__ == "__main__":
    main(pairs)
