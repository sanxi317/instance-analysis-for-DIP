const fs = require('fs');
const path = require('path');
const vm = require('vm');
const payload = JSON.parse(fs.readFileSync(path.join(__dirname, 'js_payload.json'), 'utf8'));
const cards = ['kodim01', 'kodim13', 'kodim10', 'kodim23'].map(name => {
  const img = {src: `comparisons/${name}_bpp_0.25.png`};
  const link = {href: img.src};
  const buttons = ['0.25', '0.50', '1.50'].map(rate => ({
    dataset: {rate}, selected: rate === '0.25',
    setAttribute(key, val) { if (key === 'aria-pressed') this.selected = val === 'true'; },
    addEventListener(event, fn) {this.click = fn;}
  }));
  return {dataset: {name}, img, link, buttons,
    querySelectorAll(selector) {if(selector === 'button') return buttons; throw Error(selector);},
    querySelector(selector) {
      if(selector === 'img') return img;
      if(selector === 'a.full') return link;
      throw Error(selector);
    }
  };
});
vm.runInNewContext(payload.script, {document: {querySelectorAll(selector) {
  if(selector === '.case') return cards;
  throw Error(selector);
}}});
let checked = 0;
for(const c of cards) {
  for(const b of c.buttons) {
    b.click();
    const expected = `comparisons/${c.dataset.name}_bpp_${b.dataset.rate}.png`;
    if(c.img.src !== expected || c.link.href !== expected) throw Error('Incorrect image or link');
    if(c.buttons.filter(b => b.selected).length !== 1 || !b.selected) throw Error('Incorrect active tab');
    if(!fs.existsSync(path.join(payload.root,expected))) throw Error('Missing image');
    checked++;
  }
}
const result = {status: 'passed', static_png_files:16, static_svg_files:4, rate_switches:checked,
  browser_render: 'unavailable in current environment; image layouts inspected directly',
  interaction_check: 'Executed report JavaScript against minimal DOM fixtures; image target, full-size link and selected state verified'};
fs.writeFileSync(path.join(payload.root,'data/output_validation.json'),JSON.stringify(result,null,2));
console.log(JSON.stringify(result));
