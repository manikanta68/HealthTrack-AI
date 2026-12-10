// Progressive enhancement: clicking a symptom chip adds or removes it in the text box.
// The form works without JavaScript; validation always happens on the server.
(function () {
  var field = document.getElementById("symptoms");
  var chips = document.querySelectorAll(".chip");
  if (!field || !chips.length) return;

  function items() {
    return field.value
      .split(/[,;\n]+/)
      .map(function (s) { return s.trim(); })
      .filter(Boolean);
  }

  function syncPressed() {
    var current = items().map(function (s) { return s.toLowerCase(); });
    chips.forEach(function (chip) {
      var on = current.indexOf(chip.dataset.symptom) !== -1;
      chip.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  chips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      var list = items();
      var index = list.findIndex(function (s) { return s.toLowerCase() === chip.dataset.symptom; });
      if (index === -1) list.push(chip.dataset.symptom);
      else list.splice(index, 1);
      field.value = list.join(", ");
      syncPressed();
      field.focus();
    });
  });

  field.addEventListener("input", syncPressed);
  syncPressed();
})();
