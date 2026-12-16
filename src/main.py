import csv
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# hänvisa till csv filen
rotmapp = Path(__file__).parent.parent
csv_file = rotmapp / "studietid.csv"

# elev,timmar,rattning_dagar,lektioner_utan_larare,poang
# skapa list för att spara data
elever = []
indata = []
poang = []

with open(csv_file, mode="r", encoding="utf-8") as file:
    for rad in csv.DictReader(file):
        elever.append(rad["elev"])
        indata.append([
            float(rad["timmar"]),
            float(rad["rattning_dagar"]),
            float(rad["lektioner_utan_larare"])
        ])
        poang.append(float(rad["poang"]))


# Skapar en linjär regressionsmodell.
modell = LinearRegression()  
 # Tränar modellen med träningsdata (X och y).
modell.fit(indata, poang)        

# skapa test data
print(f"Lärare skapar en ny test data.\n{"-" * 30}")
timmar_ny  = float(input("Ange studietimmar: "))
rattning_dagar_ny  = float(input("Ange antal rättningsdagar: "))
lektioner_utan_larare_ny = float(input("Ange lektioner utan lärare: "))

# Gör en förutsägelse och hämtar första resultatet.
prognos_svar = modell.predict([[timmar_ny , rattning_dagar_ny , lektioner_utan_larare_ny]])[0]        

print(
    f"Förväntad poäng ({timmar_ny } tim, {rattning_dagar_ny} dagars rättning,"
    f" {lektioner_utan_larare_ny} lektioner utan lärare): {prognos_svar:.1f} p"
)
# felsökning och åtgärder
if prognos_svar < 50:
  print("Åtgärd: Sätt in tidigt stöd.")
  if timmar_ny < 3:
    print("- Erbjud läxhjälp och enkel veckoplan.")
  if rattning_dagar_ny > 5:
    print("- Korta rättningstiden med digitala delquiz.")
  if lektioner_utan_larare_ny >= 2:
    print("- Sätt in vikarie eller färdig reservlektion.")

# Skapar ett diagram (fig) och en axel (ax).
fig, ax = plt.subplots()  
 # Skapar ett stapeldiagram.
plt.bar(elever, poang)             
 # Anger namn på X-axeln (vågrät).
plt.xlabel("Elev")           
 # Anger namn på Y-axeln (lodrät).
plt.ylabel("Poang")           
# Anger diagrammets rubrik.
plt.title("Resultat")      
# Sparar diagrammet som en bildfil.
plt.savefig("diagram.png") 