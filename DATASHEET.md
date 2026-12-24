# Datasheet of CoVeS

## Purpose

CoVeS tests detectors of false ship reports that stay consistent with each other. It also tests whether a benchmark of injected anomalies can be solved without detecting false motion. Arun Sharma made it at the University of Minnesota, Twin Cities.

## Source and collection

The U.S. Coast Guard collects the position reports of ships (Automatic Identification System, AIS), and NOAA publishes them as one file per day for United States waters. We collected no data ourselves. The benchmark uses 1 and 2 January, 1 April, 15 July, 1 October and 15 November 2023. The case study adds 31 December 2024 and 1 January 2025.

## Content

- **Instance:** a window of 64 position reports of one vessel. Each report has the time in seconds, latitude, longitude, reported speed in knots and reported course in degrees.
- **Files:** each `.npz` file holds `windows` with shape (N, 64, 5) and `mmsi` with shape (N). The time is in seconds since 1 January 1970 (UTC).
- **Identifier:** the split needs to know which windows share a vessel. Files that you build hold the public identifier of the vessel. The files in `coves-data.zip` hold a rank in its place. A comparison with the public files of NOAA can still show which vessel a window belongs to.
- **Size:** 77,034 development windows from 11,075 vessels, and 4,720 windows from 1,313 vessels in the strict test set. No vessel of the strict test set appears in the raw files of the development days. The second test day, 15 November 2023, holds 3,236 windows from 681 vessels that appear in the raw files of none of the five other days.
- **Label:** a window is genuine if we did not change it, and spoofed if our code changed it. An unknown real spoof in the raw data would carry a genuine label.
- **Spoofs:** 14 shapes of added velocity and white noise from one generator, three hand-coded spoofs, and dead reckoning. The generator also makes a constant added velocity, which serves as a control. The added velocity has a budget, which is 0.5, 1, 2 or 4 knots in the tests and a uniform draw between 0.5 and 4 knots in training. It is capped at half of the median speed of the window. The hand-coded spoofs and dead reckoning have no budget.

## Vessels

This table leaves out the second test day. The two sets hold different kinds of vessels. The strict test set keeps only vessels that were never seen on the development days, and the test day falls in another month.

| Kind | Development, vessels | Development, windows | Strict test, vessels | Strict test, windows |
|---|---|---|---|---|
| Sailing and pleasure | 32.9% | 11.6% | 60.2% | 36.0% |
| Towing and tug | 21.9% | 31.5% | 1.4% | 3.3% |
| Cargo | 14.0% | 23.5% | 17.1% | 34.6% |
| Tanker | 8.7% | 11.8% | 9.7% | 13.4% |
| Fishing | 7.4% | 6.6% | 3.6% | 3.9% |
| Passenger | 6.3% | 4.9% | 2.3% | 3.5% |
| Other | 7.6% | 9.4% | 3.2% | 4.0% |
| Not reported | 1.1% | 0.8% | 2.5% | 1.4% |
| Transceiver class A | 60.9% | 84.0% | 36.4% | 63.0% |
| Transceiver class B | 39.1% | 16.0% | 63.6% | 37.0% |

## Processing

For each vessel we sort the reports by time, keep one report for a repeated time, drop reports without a speed or course, and cut the track at gaps above 600 seconds. We drop a report that implies more than 120 km/h from the last kept one. Each piece is cut into windows of 64 reports. A window is kept if the vessel reports more than 0.5 knots at every fix, never repeats a position and covers at least 1 km. The filter keeps 19.7% of the candidate windows of the development days and 23.5% of the test day. On the test day 99.9% of the rejected windows hold a report at 0.5 knots or less.

## How representative the spoofs are

We know of no public AIS data with confirmed labels for careful spoofing of single vessels, so we cannot compare the spoofs with real ones. At 2 knots the highest mean AUC on a test group of the first test day is 0.683 for a single simple motion rule and 0.864 for a trained detector (0.731 and 0.890 on the second), so the spoofs can be told from genuine motion. The benchmark leaves out vessels at rest, takeovers of a receiver and fully invented tracks.

## Uses

- **Intended:** to compare detectors, and to check new benchmarks of injected anomalies with the eight checks of the paper.
- **Not intended:** to estimate how a detector performs in operation, or to make claims about a single vessel. A high score is no evidence that a real vessel is spoofed.
- **Possible misuse:** the generator could help to make false reports. Its shapes are simple and follow public attack models, and the paper reports which shapes detectors miss.

## Access, license and changes

The raw files are public at NOAA, and `README.md` gives the addresses. `INPUT_SHA256.txt` holds the checksums of the raw files and of the files that the code builds. The code is under the MIT License. The curated windows are under CC0 1.0. They derive from the AIS files of NOAA and the U.S. Coast Guard, which NOAA places in the public domain under CC0 1.0. NOAA intends the data for coastal and ocean planning. The [questions and answers of Marine Cadastre](https://coast.noaa.gov/data/marinecadastre/ais/faq.pdf) also repeat conditions of the Coast Guard. Among them, nobody may charge a fee for the use of AIS data or pass it on for other purposes than the approved ones. Raw material of the U.S. Government is not subject to copyright in the United States. A change of the data or of the draws will get a new version number, because it changes the scores. Version 1.0.1 changes the texts, the messages of the command and one control study. Its data, draws and scores are those of version 1.0.0. Version 1.0.2 adds the second test day, four published detectors and their records. The files and scores of the earlier versions stay the same.
