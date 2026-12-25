"""STEM-Holdout 3: written after the last freeze of the rules of Lumo 1.0 and committed before its only scoring. No rule
was changed afterwards: its score is the estimate for statements of this kind that nobody has looked at."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

SAME = [
 ("The mean distance of Mars from the Sun is 1.52 AU.", "The mean distance of Mars from the Sun is about 1.5 AU."),
 ("The concrete reached a compressive strength of 40 MPa after 28 days.", "After 28 days the concrete reached a compressive strength of 40 N/mm²."),
 ("The human genome contains about 3.2 billion base pairs.", "The human genome contains approximately 3,200,000,000 base pairs."),
 ("The processor runs at 3.6 GHz.", "The processor runs at 3600 MHz."),
 ("The river discharges 1,800 cubic metres per second.", "The river discharges 1800 m³/s."),
 ("The solution was stirred for 90 minutes.", "The solution was stirred for 1.5 h."),
 ("The solar constant is 1361 W/m².", "The solar constant is 1.361 kW/m^2."),
 ("The capacitor is charged to 12 volts.", "The capacitor is charged to 12 V."),
 ("The gear ratio lies between 3 and 4.", "The gear ratio is between 3 and 4."),
 ("The dose must not exceed 50 mg per day.", "The dose must not be more than 50 mg per day."),
 ("Bacteria break down the oil.", "The oil is broken down by bacteria."),
 ("Diamond is harder than quartz.", "Quartz is softer than diamond."),
 ("The orbit of the comet is not stable.", "The orbit of the comet is unstable."),
 ("In winter the lake freezes completely.", "The lake freezes completely in winter."),
 ("Insulin lowers the level of glucose in the blood.", "The level of glucose in the blood is lowered by insulin."),
 ("The function is continuous at the origin.", "At the origin, the function is continuous."),
 ("The new coating never cracked in the tests.", "The new coating did not crack in the tests."),
 ("The viscosity of honey is higher than the viscosity of water.", "The viscosity of water is lower than the viscosity of honey."),
 ("The telescope detected a faint galaxy.", "A faint galaxy was detected by the telescope."),
 ("Friction converts kinetic energy into heat.", "Kinetic energy is converted into heat by friction."),
]
CONFLICT = [
 ("The mean distance of Mars from the Sun is 1.52 AU.", "The mean distance of Mars from the Sun is 5.2 AU."),
 ("The human genome contains about 3.2 billion base pairs.", "The human genome contains about 32 billion base pairs."),
 ("The processor runs at 3.6 GHz.", "The processor runs at 2.4 GHz."),
 ("The solar constant is 1361 W/m².", "The solar constant is 1361 kW/m²."),
 ("The capacitor is charged to 12 volts.", "The capacitor is charged to 48 V."),
 ("The canal was opened in 1869.", "The canal was opened in 1914."),
 ("The molecule has 24 hydrogen atoms.", "The molecule has 26 hydrogen atoms."),
 ("The span between the columns is 7.5 m.", "The span between the columns is 9 m."),
 ("Diamond is harder than quartz.", "Quartz is harder than diamond."),
 ("The orbit of the comet is stable.", "The orbit of the comet is unstable."),
 ("Insulin lowers the level of glucose in the blood.", "Insulin raises the level of glucose in the blood."),
 ("The function is continuous at the origin.", "The function is discontinuous at the origin."),
 ("The glacier retreats every year.", "The glacier advances every year."),
 ("The virus survives on dry surfaces.", "The virus does not survive on dry surfaces."),
 ("The theorem holds for infinite sets.", "The theorem does not hold for infinite sets."),
 ("The alarm sounded before the valve closed.", "The alarm sounded after the valve closed."),
 ("The rock is magnetic.", "The rock is not magnetic."),
 ("The compiler is faster than the interpreter.", "The compiler is slower than the interpreter."),
 ("Shading reduces the output of the solar panel.", "Shading increases the output of the solar panel."),
 ("The process is exothermic.", "The process is endothermic."),
]
NEW = [
 ("The mean distance of Mars from the Sun is 1.52 AU.", "The mean distance of Jupiter from the Sun is 5.2 AU."),
 ("The northern slope is covered with snow.", "The southern slope is covered with snow."),
 ("The concrete reached 25 MPa after 7 days.", "The concrete reached 40 MPa after 28 days."),
 ("The first stage burns for 160 s.", "The second stage burns for 390 s."),
 ("The left ventricle pumps blood to the body.", "The right ventricle pumps blood to the lungs."),
 ("Acid was added to the water.", "Water was added to the acid."),
 ("The predator controls the population of the prey.", "The prey controls the population of the predator."),
 ("The panel delivers 300 W at noon.", "The panel delivers 80 W at sunset."),
 ("The tensile strength of the fibre is 3.5 GPa.", "The tensile strength of the matrix is 80 MPa."),
 ("The Airbus A320 seats 180 passengers.", "The Airbus A380 seats 525 passengers."),
 ("The train travels from Paris to Lyon in 2 hours.", "The train travels from Lyon to Marseille in 2 hours."),
 ("The maximum load is 12 kN.", "The minimum load is 2 kN."),
 ("Vitamin C is soluble in water.", "Vitamin D is soluble in fat."),
 ("The input voltage is 230 V.", "The output voltage is 12 V."),
 ("The reactor was shut down in 2011.", "The reactor was built in 1971."),
 ("The liver stores glycogen.", "The liver produces bile."),
 ("The algorithm sorts the list in place.", "The algorithm needs no additional memory."),
 ("Iron rusts in moist air.", "Iron does not rust in dry air."),
 ("The cable carries 400 A in winter.", "The cable carries 320 A in summer."),
 ("Neptune has 16 known moons.", "Uranus has 28 known moons."),
]

def pairs():
    for gold, kind, ps in (("same", "same fact", SAME), ("conflict", "contradiction", CONFLICT), ("new", "other thing or condition", NEW)):
        for a, b in ps: yield kind, gold, a, b

if __name__ == "__main__":
    import stem_holdout_1
    stem_holdout_1.main(pairs)
