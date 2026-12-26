import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mainFile, safeName } from '../src/files.ts';

test('the model is opened, not what it refers to', () => {
  assert.equal(mainFile(['wood.PNG', 'chair.mtl', 'chair.obj']), 2);
  assert.equal(mainFile(['scene.bin', 'scene.gltf', 'a.jpg']), 1);
  assert.equal(mainFile(['scan.ply']), 0);
  assert.equal(mainFile(['photo.png']), 0);
});

test('a name cannot leave the folder', () => {
  assert.equal(safeName('../../databases/x.db'), 'x.db');
  assert.equal(safeName('a\\b.obj'), 'b.obj');
  assert.equal(safeName('..'), 'model');
  assert.equal(safeName('dir/'), 'model');
  assert.equal(safeName('My chair.obj'), 'My chair.obj');
});
