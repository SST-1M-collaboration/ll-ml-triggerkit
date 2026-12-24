/* The menu of the versions, under the search box. Written into _static/ of every version by docs/build_versions.py, which fills DATA in. */
(function () {
  var data = /*DATA*/;
  var here = new URL("..", document.currentScript.src).href;                       // the folder of this version
  document.addEventListener("DOMContentLoaded", function () {
    var bar = document.querySelector(".wy-side-nav-search");
    if (!bar) return;
    var menu = document.createElement("select");
    menu.setAttribute("aria-label", "Version of the documentation");
    menu.style.cssText = "display: block; margin: 10px auto 0; max-width: 100%; padding: 4px 8px; font-size: 90%; color: #404040; background: #fff";
    data.versions.forEach(function (v) { menu.add(new Option(v.name, v.folder, false, v.folder === data.current)); });
    menu.addEventListener("change", function () {
      var target = here + data.root + menu.value + "/", page = location.href.split(/[?#]/)[0].slice(here.length);
      fetch(target + page, {method: "HEAD"}).then(function (r) { return r.ok; }, function () { return false; })
        .then(function (same) { location.href = target + (same ? page : "index.html"); });      // the same page, or the first one if that version does not have it
    });
    window.addEventListener("pageshow", function () { menu.value = data.current; });             // back button: the menu shows the page's version again
    bar.appendChild(menu);
  });
})();
