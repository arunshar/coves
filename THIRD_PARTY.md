# Third-party work

- **GeoTrackNet:** `coves/baselines/geotracknet.py` reimplements the method in PyTorch from the public code at `github.com/CIA-Oceanix/GeoTrackNet`, commit 7797b16a. That code is Copyright (c) 2020 IMT Atlantique/OceaniX, contributor(s): D. Nguyen, and it is under the MIT License. The first license text below is theirs.
- **OmniAnomaly:** `coves/baselines/omni_anomaly.py` rewrites the method in PyTorch after the paper and the public code at `github.com/NetManAIOps/OmniAnomaly`, commit 7fb0e0a, which is under the MIT License. The text is at the end of this file.
- **GRU of Agrebi et al.:** `coves/baselines/agrebi_gru.py` follows the settings in their paper and copies no line of their repository.
- **MultiRocket-Hydra and isolation forest:** the release loads aeon and scikit-learn (both BSD-3-Clause) as installed packages and holds no file of them.
- **TrAISformer:** this release holds no TrAISformer code. The wrapper loads `models.py` from a copy that you download, and that file is under the CeCILL-C license.
- **Published benchmark:** this release holds no file of Hwang et al. The audit record holds counts and scores that we computed from their files, and the values that we copied from Table 6 of their paper.

> MIT License
>
> Copyright (c) 2020 IMT Atlantique/OceaniX, contributor(s) : D. Nguyen
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

License of OmniAnomaly:

> MIT License
>
> Copyright (c) 2021 NetManAIOps-OmniAnomaly
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
