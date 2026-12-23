# Spotter

An iPhone app that names what you point it at, using the camera and LiDAR.
It knows about 10,000 kinds of things, works offline, and says "Not sure" instead of bluffing.

## Install

1. Open the latest green run of **Build IPA** under Actions and download **Spotter**. Unzip it.
2. Install `Spotter.ipa` with [Sideloadly](https://sideloadly.io) or [AltStore](https://altstore.io) and your Apple ID.
   The IPA is unsigned, so it can't be installed without a tool like these.
   With a free Apple ID it has to be reinstalled every 7 days.

Needs iOS 17. Measuring needs LiDAR (iPhone 12 Pro or a later Pro, iPad Pro 2020 or later);
on other phones it runs from the camera alone.

## How it decides

- **Where things are:** Vision outlines, shapes that stick out of flat surfaces in the LiDAR depth, and the cross in the middle.
- **What they are:** a SigLIP 2 image model compared with 10,000 WordNet-based names. If it can't tell the breed, it says "dog".
- **Sure** needs a score that was at least 95% right on the tuning photos, and several looks that agree. `calibration.json` in the build has the result on photos of kinds it wasn't tuned on.
- **LiDAR check:** a "car" 10 cm long or a completely flat "dog" is marked as a possible toy or picture.

**Obstacle beeps** (LiDAR only) start at 2.5 m and speed up as you get closer. The speaker button turns them off.
They can miss glass, mirrors, thin or very dark things, steps down and anything under about 12 cm, so they don't replace a cane.

Don't use it to decide what is safe to eat, take or touch.

## Build

`tools/` builds the model and vocabulary, `App/` is the app, and `.github/workflows/ipa.yml` runs both.
On a Mac: put the `model` artifact in `App/Generated`, run `xcodegen`, open `Spotter.xcodeproj`.
