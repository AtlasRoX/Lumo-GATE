"""STEM-Holdout 4: written after the freeze of the rules of Lumo 1.1 and committed before its only scoring. It asks for
what 1.1 added (words that exclude each other, the one thing that fits a description, number words, opposites that name
a thing) and for the traps that come with it."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

SAME = [
 ("The half-value layer of lead for this beam is 12 mm.", "The half-value layer of lead for this beam is 1.2 cm."),
 ("The propeller turns at 2,700 rpm.", "The propeller turns at 45 Hz."),
 ("The probe contains thirty-two electrodes.", "The probe contains 32 electrodes."),
 ("The density of mercury is 13.6 g/cm³.", "The density of mercury is 13,600 kg/m³."),
 ("The kettle holds 1.7 litres of water.", "The kettle holds 1700 mL of water."),
 ("The sensor drifts by less than 0.5 % per year.", "The sensor drifts by less than 0.5 percent per year."),
 ("Hydrogen is the lightest element.", "The lightest element is hydrogen."),
 ("The colour of the indicator depends on the acidity.", "The color of the indicator depends on the acidity."),
 ("The surface is oxidised by the plasma.", "The plasma oxidizes the surface."),
 ("Increasing the load reduces the life of the bearing.", "Reducing the load increases the life of the bearing."),
 ("The new valve is lighter than the old valve.", "The old valve is heavier than the new valve."),
 ("The enzyme is not active at low pH.", "The enzyme is inactive at low pH."),
 ("The telescope was launched in 1990.", "In 1990, the telescope was launched."),
 ("The cable carries a current of 0.8 kA.", "A current of 800 A is carried by the cable."),
 ("The melting point of tin is 232 °C.", "Tin has a melting point of 505 K."),
 ("The antenna is shielded by a copper mesh.", "A copper mesh shields the antenna."),
 ("The trial included two hundred volunteers.", "The trial included 200 volunteers."),
 ("The tank must not hold more than 40 L.", "The tank must hold at most 40 L."),
 ("The laser emits light at 532 nm.", "The laser emits light at 0.532 µm."),
 ("The pressure drop increases with the flow rate.", "A higher flow rate increases the pressure drop."),
]
CONFLICT = [
 ("The density of mercury is 13.6 g/cm³.", "The density of mercury is 1.36 g/cm³."),
 ("The probe contains thirty-two electrodes.", "The probe contains thirty-six electrodes."),
 ("The cable carries a current of 0.8 kA.", "The cable carries a current of 80 A."),
 ("The most common isotope of carbon is carbon-12.", "The most common isotope of carbon is carbon-13."),
 ("The densest planet of the Solar System is Earth.", "The densest planet of the Solar System is Saturn."),
 ("The main product of the reaction is ammonia.", "The main product of the reaction is water."),
 ("Bromine is a liquid at room temperature.", "Bromine is a gas at room temperature."),
 ("The platypus is a mammal.", "The platypus is a bird."),
 ("Marble is a metamorphic rock.", "Marble is a sedimentary rock."),
 ("The satellite was launched on 4 October 1957.", "The satellite was launched on 14 October 1957."),
 ("Energy is a scalar.", "Energy is a vector."),
 ("The alloy is ferromagnetic at room temperature.", "The alloy is paramagnetic at room temperature."),
 ("The solution is miscible with water.", "The solution is immiscible with water."),
 ("Reduction occurs at the cathode.", "Reduction occurs at the anode."),
 ("The electrons move from the anode to the cathode.", "The electrons move from the cathode to the anode."),
 ("The filter removes 99 % of the particles.", "The filter removes 60 % of the particles."),
 ("The new valve is lighter than the old valve.", "The new valve is heavier than the old valve."),
 ("The membrane is permeable to oxygen.", "The membrane is not permeable to oxygen."),
 ("The dose reduces the growth of the tumour.", "The dose increases the growth of the tumor."),
 ("The largest organ of the human body is the skin.", "The largest organ of the human body is the liver."),
]
NEW = [
 ("The pressure at the inlet is 4 bar.", "The pressure at the outlet is 4 bar."),
 ("The left lung has two lobes.", "The right lung has three lobes."),
 ("The anode is cooled with water.", "The cathode is cooled with water."),
 ("One of the main products is ammonia.", "One of the main products is water."),
 ("The mixture contains ammonia.", "The mixture contains water."),
 ("Acute exposure causes headaches.", "Chronic exposure causes headaches."),
 ("The 2014 survey covered 120 lakes.", "The 2019 survey covered 150 lakes."),
 ("Season 2 has ten episodes.", "Season 3 has twelve episodes."),
 ("The density of mercury is 13.6 g/cm³.", "The density of bromine is 3.1 g/cm³."),
 ("The alloy melts at 900 K.", "The alloy softens at 700 K."),
 ("The beam is made of oak.", "The beam is made of oak and steel."),
 ("Bromine is a liquid at 20 °C.", "Bromine is a gas at 80 °C."),
 ("The reaction yields 5 g of salt at 300 K.", "The reaction yields 8 g of salt at 350 K."),
 ("The robot was designed by Tanaka.", "The robot was built by Schmidt."),
 ("Cooling the sample changes its colour.", "Heating the sample changes its colour."),
 ("The largest lake in the region is deep.", "The largest lake in the region is cold."),
 ("Enzyme A activates enzyme B.", "Enzyme B activates enzyme A."),
 ("The first stage burns kerosene.", "The second stage burns hydrogen."),
 ("Most of the samples were solid.", "Some of the samples were liquid."),
 ("The plant uses 40 MW in summer.", "The plant uses 55 MW in winter."),
]

def pairs():
    for gold, kind, ps in (("same", "same fact", SAME), ("conflict", "contradiction", CONFLICT), ("new", "other thing or condition", NEW)):
        for a, b in ps: yield kind, gold, a, b

if __name__ == "__main__":
    import stem_holdout_1
    stem_holdout_1.main(pairs)
