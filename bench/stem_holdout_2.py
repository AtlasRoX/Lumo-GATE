"""STEM-Holdout 2: written after the second freeze of the rules and committed before its first scoring. Beside the kinds
of stem_holdout_1.py it holds exchanged roles, parts of one machine, and statements for other conditions."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

SAME = [
 ("The latent heat of vaporisation of water is 2257 kJ/kg.", "The latent heat of vaporisation of water is 2.257 MJ/kg."),
 ("The wall is 250 mm thick.", "The wall is 25 cm thick."),
 ("The probe weighs 722 kilograms.", "The probe weighs 0.722 tonnes."),
 ("The orbital period of the satellite is 90 minutes.", "The orbital period of the satellite is 1.5 hours."),
 ("Seawater contains about 3.5 % salt.", "Seawater contains approximately 3.5 percent salt."),
 ("The chip dissipates 95 W at full load.", "At full load, the chip dissipates 0.095 kW."),
 ("The leakage current stays below 5 µA.", "The leakage current stays below 0.005 mA."),
 ("The activation energy of the process is 1.1 eV.", "The process has an activation energy of 1.1 eV."),
 ("The bridge spans 1,280 metres.", "The bridge spans 1.28 km."),
 ("The Young's modulus of the fibre is 230 GPa.", "The fibre has a Young's modulus of 230,000 MPa."),
 ("The rotor is driven by a hydraulic motor.", "A hydraulic motor drives the rotor."),
 ("Chlorine oxidises the iodide ions.", "The iodide ions are oxidised by chlorine."),
 ("Lead is denser than iron.", "Iron is less dense than lead."),
 ("The gas is not toxic.", "The gas is nontoxic."),
 ("The surface of the membrane is hydrophobic.", "The membrane surface is hydrophobic."),
 ("During charging the electrode expands.", "The electrode expands during charging."),
 ("The spring never exceeds its elastic limit.", "The spring does not exceed its elastic limit."),
 ("Moisture lowers the resistance of the insulation.", "The resistance of the insulation is lowered by moisture."),
 ("The mutation has no effect on fertility.", "The mutation does not affect fertility."),
 ("The two methods give the same result.", "The same result is given by the two methods."),
]
CONFLICT = [
 ("The latent heat of vaporisation of water is 2257 kJ/kg.", "The latent heat of vaporisation of water is 334 kJ/kg."),
 ("The wall is 250 mm thick.", "The wall is 250 cm thick."),
 ("The probe weighs 722 kilograms.", "The probe weighs 1,450 kilograms."),
 ("Seawater contains about 3.5 % salt.", "Seawater contains about 9 % salt."),
 ("The leakage current stays below 5 µA.", "The leakage current reaches 40 µA."),
 ("The bridge spans 1,280 metres.", "The bridge spans 980 metres."),
 ("The activation energy of the process is 1.1 eV.", "The process has an activation energy of 0.4 eV."),
 ("The tower was completed in 1931.", "The tower was completed in 1942."),
 ("Lead is denser than iron.", "Iron is denser than lead."),
 ("The gas is toxic to fish.", "The gas is nontoxic to fish."),
 ("Moisture lowers the resistance of the insulation.", "Moisture raises the resistance of the insulation."),
 ("The electrode expands during charging.", "The electrode contracts during charging."),
 ("The mutation causes deafness in mice.", "The mutation does not cause deafness in mice."),
 ("The series converges for every positive number.", "The series diverges for every positive number."),
 ("The valve opens before the pump starts.", "The pump starts before the valve opens."),
 ("The welded joint passed the pressure test.", "The welded joint failed the pressure test."),
 ("The amplifier is linear in this range.", "The amplifier is nonlinear in this range."),
 ("Smoking increases the risk of stroke.", "Smoking lowers the risk of stroke."),
 ("The isotope is stable.", "The isotope is radioactive."),
 ("The new alloy is cheaper than titanium.", "The new alloy is more expensive than titanium."),
]
NEW = [
 ("The upper bearing failed after 200 hours.", "The lower bearing failed after 200 hours."),
 ("The inlet valve is made of bronze.", "The outlet valve is made of bronze."),
 ("The melting point of gallium is 29.8 °C.", "The melting point of indium is 156.6 °C."),
 ("The hot side of the exchanger is made of steel.", "The cold side of the exchanger is made of steel."),
 ("Zinc displaces copper from the solution.", "Copper displaces silver from the solution."),
 ("The pressure of the gas raises the temperature of the wall.", "The temperature of the wall raises the pressure of the gas."),
 ("Heat flows from the engine to the coolant.", "Heat flows from the coolant to the radiator."),
 ("The resistance of the wire is 12 Ω at 20 °C.", "The resistance of the wire is 14 Ω at 60 °C."),
 ("Before annealing the hardness was 210 HV.", "After annealing the hardness was 140 HV."),
 ("The Boeing 747 has four engines.", "The Boeing 777 has two engines."),
 ("The steel contains 0.2 % carbon.", "The steel contains 1.4 % manganese."),
 ("The beam is 6 m long.", "The beam is 300 mm deep."),
 ("In 2015 the plant produced 40 GWh.", "In 2021 the plant produced 55 GWh."),
 ("The enzyme works best at pH 7.", "The enzyme was isolated from yeast."),
 ("The left wing carries two fuel tanks.", "The right wing carries two fuel tanks."),
 ("The drug lowers blood pressure in adults.", "The drug lowers blood pressure in children."),
 ("The current through the first resistor is 2 A.", "The current through the second resistor is 3 A."),
 ("The voltage across the diode is 0.7 V.", "The voltage across the resistor is 4.3 V."),
 ("The sensor measures the speed of the shaft.", "The sensor measures the temperature of the shaft."),
 ("The mean of the sample is 4.2.", "The median of the sample is 3.9."),
]

def pairs():
    for gold, kind, ps in (("same", "same fact", SAME), ("conflict", "contradiction", CONFLICT), ("new", "other thing or condition", NEW)):
        for a, b in ps: yield kind, gold, a, b

if __name__ == "__main__":
    import stem_holdout_1
    stem_holdout_1.main(pairs)
