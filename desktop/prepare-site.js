// Copies the website (page, model, knowledge, fonts, Code Studio) into dist/ so the app carries everything and works offline.
const fs = require("fs"), path = require("path");
const root = path.join(__dirname, ".."), dist = path.join(__dirname, "dist");
fs.rmSync(dist, { recursive: true, force: true }); fs.mkdirSync(dist);
for (const item of ["index.html", "model", "knowledge", "fonts", "plugins", "studio"]) fs.cpSync(path.join(root, item), path.join(dist, item), { recursive: true });
console.log("site copied to", dist);
