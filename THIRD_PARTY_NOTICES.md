# Third-party notices

CyNSD is licensed under [MIT](LICENSE). Dependencies retain their own copyrights and terms. The [README](README.md#third-party-libraries) indexes their use and license links.

## Distributed documentation

The generated offline reader includes CyDoc 0.2.0 code and styles, licensed under MIT. Its complete notice is retained in [Documentation/DocData/CyDoc.LICENSE.txt](Documentation/DocData/CyDoc.LICENSE.txt), copied from [.CyDocBuild/notices/CyDoc.LICENSE.txt](.CyDocBuild/notices/CyDoc.LICENSE.txt) by the documentation build wrapper. Distribute that file with the complete reader.

No optional CyDoc media module or Three.js runtime is included. marked, PrismJS, esbuild and TypeScript are generation/development tools from the separate CyDoc checkout, not Node.js runtime requirements for readers. Their original package notices remain in that toolchain.

## Source-build dependencies

CyNNL 0.4.0 is a separate required checkout/package under MIT. doctest 2.4.11 is used for tests under MIT. Optional GPU builds use volk (MIT), Vulkan headers (per-file Apache-2.0 OR MIT, with the repository's stated exceptions), and Slang (Apache-2.0 with LLVM exception and its bundled-component notices). Preserve the complete notices from the exact dependency distributions when redistributing them. Vulkan implementations and SDK tools are supplied separately and retain their vendor terms.

This repository does not vendor those dependency sources or publish compiled library/CLI packages. A binary distributor must carry the notices for the components actually included in its package.
