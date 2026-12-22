<p align="center"><img src="docs/icon.png" width="140" alt=""></p>

# The Dig Remaster

Nieoficjalny, fanowski remaster gry **The Dig** (LucasArts, 1995) na **Windows 10/11** i **Linux**.
Nowoczesny pixel art, prawdziwy widescreen, dynamiczne światło, 60 kl./s, zremasterowany dźwięk i sterowanie jak w dzisiejszych przygodówkach.

**Potrzebujesz własnej kopii gry (wersja CD).** Repozytorium i paczki nie zawierają jej plików.

*[English below](#english)*

![Lokacja w remasterze](docs/lokacja.jpg)

## Pobieranie

Gotowe wersje są w zakładce [Releases](../../releases/latest):

| System | Plik |
|---|---|
| Windows 10 / 11 (64-bit) | `DigRemaster-windows.zip` |
| Linux (64-bit, glibc 2.38+) | `DigRemaster-linux.tar.gz` |

1. Rozpakuj paczkę do zwykłego folderu (nie do Program Files).
2. Połóż obok programu obraz swojej płyty: `.bin`, `.iso` albo `.zip`, także podzielony (`.zip.001`, `.002`, ...).
3. Uruchom `DigRemaster`. Za pierwszym razem program sam rozpakuje grę.

## Co się zmieniło

Po lewej oryginał, po prawej remaster (przełącznik F9 w grze):

![Porównanie](docs/porownanie.jpg)

- **Pixel art na nowo.** Dwa razy gęstsza siatka pikseli, pełna paleta kolorów, bez ditheringu. Pracuje nad tym mała sieć neuronowa w czasie gry, na Twoim komputerze. Do wyboru też wygląd malarski i oryginał.
- **Prawdziwe 16:9.** Szerokie lokacje pokazują więcej planszy, nic nie jest rozciągnięte. Obsługa 1080p, 1440p, 4K, 16:10 i 21:9.
- **Filmy na cały ekran.** Kadr dobrany osobno do każdego ze 196 ujęć. W opcjach można wrócić do 4:3.
- **Światło, cienie, cząsteczki.** Poświata, smugi światła, cienie postaci zależne od otoczenia, kurz w powietrzu.
- **60 kl./s.** Płynna kamera i ruch postaci. Rysowane animacje zachowują oryginalne tempo.
- **Dźwięk.** Mastering 48 kHz w czasie rzeczywistym: góra pasma, bas, przestrzeń stereo.
- **Wygoda.** Podświetlanie obiektów, bieg, chodzenie z klawiatury i pada, szybki zapis, autozapis, dziennik rozmów, przewijanie, duże napisy.

![Podświetlanie obiektów](docs/podswietlanie.jpg)
![Film na pełnym ekranie](docs/film.jpg)
![Kryształ](docs/krysztal.jpg)
![Krajobraz](docs/krajobraz.jpg)
![Ogród](docs/ogrod.jpg)

## Sterowanie

| Klawiatura i mysz | Pad | Działanie |
|---|---|---|
| lewy / prawy przycisk | A / X | idź, użyj / ekwipunek |
| dwuklik, Shift | LT | bieg |
| WASD, strzałki | D-pad | chodzenie bezpośrednie |
| Tab (trzymaj) | Y | pokaż wszystko, czego można użyć |
| Q / E | LB / RB | kursor na poprzedni / następny obiekt |
| . | B | pomiń kwestię |
| Esc | Back | pomiń scenę |
| F (trzymaj) | RT | przewijanie |
| L | R3 | dziennik rozmów |
| F5 | Start | menu, zapis, opcje |
| F6 / F7 | | szybki zapis / wczytanie |
| F1 | L3 | pełna lista klawiszy |

## Budowanie

```
scripts/build.sh linux
scripts/build.sh windows
```

Skrypt (Ubuntu 24.04) pobiera ScummVM 2026.4.0 i biblioteki, nakłada `patches/` i składa paczkę w `dist/`.

## Prawa

The Dig © 1995 LucasArts. Projekt nie jest związany z Lucasfilm ani Disneyem. Zrzuty ekranu służą tylko do pokazania działania programu.
Kod: GPLv3, na bazie [ScummVM](https://www.scummvm.org). Sieć: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD), uruchamiana przez [ncnn](https://github.com/Tencent/ncnn). Pozostałe licencje: `THIRD_PARTY.txt`.

---

## English

An unofficial fan remaster of **The Dig** (LucasArts, 1995) for **Windows 10/11** and **Linux**: modern pixel art, true widescreen, dynamic light, 60 fps motion, remastered sound and present-day controls. It is a modified [ScummVM](https://www.scummvm.org).

**You need your own copy of the game (CD version).** No game files are included. Unpack a [release](../../releases/latest), put your disc image (`.bin`, `.iso`, `.zip` or split `.zip.001`) beside the program and start `DigRemaster`. The interface follows the language of your system. Press F1 in the game for all controls; movies can be switched back to 4:3 under F5, Options, Game.
