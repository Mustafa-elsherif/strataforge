import os
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
url=os.getenv('STRATAFORGE_TEST_URL','http://127.0.0.1:8765')
Path('artifacts/browser').mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    executable=os.getenv('CHROMIUM_PATH')
    b=p.chromium.launch(headless=True,executable_path=executable or None,args=['--no-sandbox'])
    for size in [{'width':1440,'height':900},{'width':390,'height':844}]:
        page=b.new_page(viewport=size);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(url,wait_until='domcontentloaded');expect(page.locator('#source')).to_contain_text('SYNTHETIC');page.locator('[name=target_mpa]').fill('10');page.locator('#form button[type=submit]').click();expect(page.locator('#rows button').first).to_be_visible(timeout=30000);expect(page.locator('#physics')).to_contain_text('Illustrative elastic bounds');assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+2');page.locator('#thermal button[type=submit]').click();expect(page.locator('#thermalPlot svg')).to_be_visible();page.locator('#review').click();expect(page.locator('#reviewText')).to_contain_text('deterministic');assert not errors,errors;print('browser passed',size)
        page.screenshot(path='artifacts/browser/'+str(size['width'])+'.png',full_page=True)
        page.close()
    b.close()
