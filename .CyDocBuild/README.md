# Build the CyNSD manual

The documentation uses **CyDoc 0.2.0** and Node.js 22 or later. These are generation tools; readers only need the complete `Documentation/` folder and a browser.

Prepare the official CyDoc checkout separately from the CyNSD repository:

~~~sh
git clone --branch v0.2.0 --depth 1 https://github.com/MrMybal/CyDoc.git
cd CyDoc
npm ci
npm run build
~~~

From the CyNSD root, using the actual relative or absolute path to that built checkout:

~~~sh
node .CyDocBuild/build.mjs --cydoc ../CyDoc
node .CyDocBuild/build.mjs --cydoc ../CyDoc --check
~~~

Alternatively set `CYDOC_DIR` and run `npm run build --prefix .CyDocBuild`. The wrapper rejects any package version other than 0.2.0. Both build and check regenerate the export. No registry package named cydoc is used.

Edit `manual/en/` first, increment `revision` when meaning changes, then translate every page under `manual/fr/` and update `sourceRevision`. Keep IDs, explicit anchors and parents identical. Add any local illustrations under `assets/`. The compiler validates both languages and links before writing `Documentation/Documentation.html` and `Documentation/DocData/`. Do not edit generated data or bundles.

The manual is text and static diagrams only; no optional media readers or Three.js are included. Keep authoring sources, build tooling and working notes out of the generated human manual. Existing Markdown architecture and format references remain under `docs/` for repository users.
