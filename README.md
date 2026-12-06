<p align="center">
  <img src="assets/planetaria-logo.svg" width="112" alt="Planetaria logo">
</p>

<h1 align="center">Planetaria</h1>

<p align="center"><strong>Grow a planet from a seed. Choose a moment in its history. Make it your world.</strong></p>

<p align="center">
  <a href="https://github.com/Lemomation/Planetaria/releases/latest"><img src="https://img.shields.io/github/v/release/Lemomation/Planetaria?style=for-the-badge&amp;label=Download&amp;color=2F7184" alt="Download the latest release"></a>
  <a href="https://github.com/Lemomation/Planetaria/stargazers"><img src="https://img.shields.io/github/stars/Lemomation/Planetaria?style=for-the-badge&amp;logo=github&amp;color=E0B45C" alt="GitHub star count"></a>
  <a href="https://ko-fi.com/lemomation"><img src="https://img.shields.io/badge/Support-Ko--fi-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Support Lemomation on Ko-fi"></a>
</p>

Planetaria is a desktop worldbuilding studio that starts with plate tectonics rather than a blank map. Watch continents drift, freeze the epoch whose coastlines you like, then sculpt the terrain and explore how elevation, winds and ocean currents shape its climate.

![Planetaria project menu](menu.png)

## Get Planetaria

**Windows (x86-64):** Open the [latest release](https://github.com/Lemomation/Planetaria/releases/latest) and choose a file under **Assets**:

| Download | How to use it |
| --- | --- |
| `Planetaria-Setup.exe` | Run the installer, then launch Planetaria from the Start menu. |
| `Planetaria.exe` | Run the standalone app without installing it. |

## Your first planet

1. **Set the initial conditions.** Choose **New Planet**, pick an archetype and set the continental crust fraction and ocean coverage. Keep the world seed to revisit the same starting conditions, or randomize it for a different planet.
2. **Find a coastline worth keeping.** Select **Run Tectonic Drift Simulation** and scrub through the timeline. Turn on **Split View** to see the terrain beside its plates or boundary stress, then choose **Freeze Epoch & Enter Sculptor**.
3. **Shape the landscape.** Raise a mountain range or lower a basin with the terrain brushes. Select **Recalculate Climate from Terrain**, then switch to the precipitation and temperature layers to see how the new geography affects them.
4. **Keep the story with the map.** Add worldbuilding notes and save the planet locally. The next time you open Planetaria, select **Explore Globe** on its project card to pick up where you left off.

## Build from source

With [stable Rust and Cargo](https://rustup.rs/) installed:

```sh
git clone https://github.com/Lemomation/Planetaria.git
cd Planetaria
cargo run --release -p planetaria-app
```

The desktop app uses **egui** for its tools and **wgpu** for the globe renderer. If you’re working on the simulation itself, you can run its tests without launching the UI:

```sh
cargo test -p planetaria-core -p planetaria-tectonics -p planetaria-streaming
```

| Inside the workspace | Responsibility |
| --- | --- |
| [`planetaria-core`](crates/planetaria-core) | Planet parameters, seeded randomness and cubed-sphere coordinates |
| [`planetaria-tectonics`](crates/planetaria-tectonics) | Tectonic history, terrain generation, climate and world saves |
| [`planetaria-streaming`](crates/planetaria-streaming) | Tile meshes, textures and level-of-detail streaming |
| [`planetaria-app`](crates/planetaria-app) | Desktop interface, interactive globe renderer and release updater |

---

Built by [Lemomation](https://github.com/Lemomation) · [Report an issue](https://github.com/Lemomation/Planetaria/issues) · [CI status](https://github.com/Lemomation/Planetaria/actions/workflows/ci.yml) · MIT licensed
