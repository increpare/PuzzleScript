#!/usr/bin/env node
'use strict';
// Regression tests for the smart rule autocomplete (RuleTransform).
// Run: node src/tests/test_rule_transform.js (also run by `npm test`).
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const srcDir = path.join(__dirname, '..');

// The real tokenizeRuleLine from compiler.js (self-contained: string ops only).
const compilerSrc = fs.readFileSync(path.join(srcDir, 'js', 'compiler.js'), 'utf8');
const tokenizeMatch = compilerSrc.match(/function tokenizeRuleLine\(line\) \{[\s\S]*?\n\}/);
if (!tokenizeMatch) {
    console.error('FAIL: could not extract tokenizeRuleLine from compiler.js');
    process.exit(1);
}

const rtSrc = fs.readFileSync(path.join(srcDir, 'js', 'codemirror', 'rule-transform.js'), 'utf8');

const sandbox = { console };
vm.createContext(sandbox);
vm.runInContext(tokenizeMatch[0], sandbox, { filename: 'tokenizeRuleLine.js' });
vm.runInContext(rtSrc, sandbox, { filename: 'rule-transform.js' });
const RuleTransform = vm.runInContext('RuleTransform', sandbox);

// [name, previous rule line, typed direction, expected suggestion or null]
const cases = [
    // Existing behaviour: prefix mirror/rotate.
    ['prefix mirror up->down', 'up [ > Player | Crate ] -> [ > Player | > Crate ]', 'down', 'down [ > Player | Crate ] -> [ > Player | > Crate ]'],
    ['prefix rotate up->right', 'up [ > Player | Crate ] -> [ > Player | > Crate ]', 'right', 'right [ > Player | Crate ] -> [ > Player | > Crate ]'],
    ['same direction gives nothing', 'up [ > Player | Crate ] -> [ > Player | > Crate ]', 'up', null],
    // (c) prelude modifiers are kept.
    ['rigid kept', 'rigid up [ > Player | Crate ] -> [ > Player | > Crate ]', 'down', 'rigid down [ > Player | Crate ] -> [ > Player | > Crate ]'],
    ['late + kept', 'late + up [ Player ] -> [ Player ]', 'down', 'late + down [ Player ] -> [ Player ]'],
    // Codex review 6210484110, finding 1: `random` is a prelude modifier too.
    ['random direction kept', 'random up [ Player_u | Crate ] -> [ up Player | Crate ]', 'down', 'random down [ Player_d | Crate ] -> [ down Player | Crate ]'],
    ['random kept, directionless suffix', 'random [ marshmallow_u fire ] -> [ roasted_u fire ]', 'down', 'random [ marshmallow_d fire ] -> [ roasted_d fire ]'],
    ['random up same direction gives nothing', 'random up [ Player ] -> [ Player ]', 'up', null],
    // (d) relative markers: ^/v swap under mirrors, stay under rotations.
    ['^ flips to v under mirror', 'up [ ^ Player | Crate ] -> [ > Player | > Crate ]', 'down', 'down [ v Player | Crate ] -> [ > Player | > Crate ]'],
    ['v flips to ^ under mirror', 'up [ v Player ] -> [ Player ]', 'down', 'down [ ^ Player ] -> [ Player ]'],
    ['^ stays under rotation', 'up [ ^ Player | Crate ] -> [ > Player | > Crate ]', 'right', 'right [ ^ Player | Crate ] -> [ > Player | > Crate ]'],
    ['> stays everywhere', 'up [ > Player | Crate ] -> [ > Player | > Crate ]', 'down', 'down [ > Player | Crate ] -> [ > Player | > Crate ]'],
    // (a) no prefix: direction inferred from object suffixes.
    ['suffix mirror _u->_d', '[ marshmallow_u fire ] -> [ roasted_u fire ]', 'down', '[ marshmallow_d fire ] -> [ roasted_d fire ]'],
    ['suffix rotate _u->_r', '[ marshmallow_u fire ] -> [ roasted_u fire ]', 'right', '[ marshmallow_r fire ] -> [ roasted_r fire ]'],
    ['suffix rotate _u->_l', '[ marshmallow_u fire ] -> [ roasted_u fire ]', 'left', '[ marshmallow_l fire ] -> [ roasted_l fire ]'],
    ['no suffix and no prefix gives nothing', '[ > Player | Crate ] -> [ > Player | > Crate ]', 'down', null],
    ['suffix same direction gives nothing', '[ marshmallow_u fire ] -> [ roasted_u fire ]', 'up', null],
    // Word directions inside cells transform.
    ['word direction in cell', 'up [ up Player ] -> [ up Player ]', 'down', 'down [ down Player ] -> [ down Player ]'],
];

let failed = 0;
for (const [name, line, dir, expected] of cases) {
    let actual;
    try {
        actual = RuleTransform.tryTransformRuleLine(line, dir);
    } catch (err) {
        actual = 'THREW: ' + err.message;
    }
    if (actual === expected) {
        console.log(`ok - ${name}`);
    } else {
        failed++;
        console.log(`FAIL - ${name}\n  line:     ${line}\n  typed:    ${dir}\n  expected: ${expected}\n  actual:   ${actual}`);
    }
}
console.log(failed === 0 ? `\n${cases.length}/${cases.length} rule-transform tests passed` : `\n${failed} of ${cases.length} rule-transform tests FAILED`);
process.exit(failed === 0 ? 0 : 1);
