# Dutch Bus Driver VR: kaartdata

Kaartpakketten voor **Dutch Bus Driver VR** (Meta Quest 3). Als er een gebied bijkomt, komt het hier te staan.

| Bestand | Inhoud |
|---|---|
| `manifest.json` | lijst van alle gebieden: naam, versie, grootte, bestanden |
| `maps/<regio>.ybus` | het kaartpakket: wegen, gebouwen, haltes, lijnen en dienstregeling. Wordt via Git LFS opgeslagen. |
| `maps/<regio>_map.png` | 2D-kaart voor het navigatiescherm en de kaarttafel |
| `tools/` | scripts die de pakketten maken uit OpenStreetMap en GTFS |

## Gebieden

| Regio | Gebied | Status |
|---|---|---|
| `haarlem` | Haarlem-centrum, ongeveer 7 × 7 km | klaar |
| `haarlem15` | cirkel van 15 km rond Haarlem (alleen Noord-Holland) | klaar |
| `noordholland` | heel Noord-Holland | in aanbouw |

## Een gebied toevoegen

```
python -I tools/extract_osm.py noord-holland.osm.pbf osm_<regio>.json <regio>
python -I tools/build_timetable.py gtfs-nl.zip timetable_<regio>.json <regio>
python -I tools/build_region.py osm_<regio>.json timetable_<regio>.json out
```

Zet daarna `out/StreamingAssets/Maps/<regio>.ybus` en `out/Resources/Maps/<regio>_map.png` in `maps/`. Maak een release met beide bestanden:

```
gh release create <regio>-v<versie> maps/<regio>.ybus maps/<regio>_map.png
```

Voeg het gebied toe aan `manifest.json` (met `packUrl`, `mapUrl`, `bytes`, `sha256`, `version`) en voer een commit en push uit. De game leest `manifest.json` en downloadt de pakketten uit de releases (zonder downloadlimiet).

Het gebied voeg je eerst toe aan `REGIONS` in `extract_osm.py` en in `build_timetable.py`. Bij een cirkel komt het middelpunt ook in `CENTRES` in `build_region.py`.

## Bronnen en licentie

- Kaart: © OpenStreetMap-bijdragers, [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/). De kaartpakketten zijn een afgeleide database onder dezelfde licentie.
- Dienstregeling: de GTFS-feed van OVapi (gtfs.ovapi.nl).
