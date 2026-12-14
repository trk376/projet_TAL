/*
 * Validation des réponses de l'assistant, pour les techniciens (interface standard).
 *  - Sur toutes les pages : un badge « N réponse(s) à valider » avec la liste des tickets.
 *  - Sur la page d'un ticket : un encadré « Ajouter à la mémoire » / « Ne pas ajouter ».
 * Le serveur (ajax/validation.php) refuse tout autre profil : rien ne s'affiche alors.
 */
(function () {
    'use strict';

    var base = (window.CFG_GLPI && window.CFG_GLPI.root_doc) || '';
    var url = base + '/plugins/assistantia/ajax/validation.php';
    var m = window.location.href.match(/ticket\.form\.php\?(?:.*&)?id=(\d+)/i)
        || window.location.pathname.match(/\/Ticket\/(\d+)(?:\/|$)/i);
    var ticketId = m ? m[1] : null;

    var DELAI_BADGE = 60000, DELAI_DECIDEE = 5000, DELAI_TICKET = 15000;

    function el(tag, attrs, texte) {
        var e = document.createElement(tag);
        Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
        if (texte) { e.textContent = texte; }
        return e;
    }

    function style() {
        var s = document.createElement('style');
        s.textContent =
            '#assistantia-validation{border:1px solid rgba(214,140,0,.45);background:rgba(214,140,0,.07);' +
            'border-radius:8px;padding:10px 14px;margin:8px 0 12px;width:100%;font-size:.95em}' +
            '#assistantia-validation.fait{border-color:rgba(40,150,80,.4);background:rgba(40,150,80,.06)}' +
            '#assistantia-validation.flottant{position:fixed;right:20px;bottom:90px;width:380px;z-index:2000;' +
            'background:#fff;box-shadow:0 4px 16px rgba(0,0,0,.15)}' +
            '#assistantia-validation .actions{margin-top:8px;display:flex;gap:8px;flex-wrap:wrap}' +
            '#assistantia-badge{position:fixed;left:20px;bottom:20px;z-index:2000;font-size:.9em}' +
            '#assistantia-badge>button{border-radius:16px;padding:4px 12px;box-shadow:0 2px 8px rgba(0,0,0,.15)}' +
            '#assistantia-badge ul{background:#fff;border:1px solid rgba(0,0,0,.15);border-radius:8px;' +
            'list-style:none;margin:0 0 6px;padding:6px 0;max-height:300px;overflow:auto;min-width:260px;' +
            'box-shadow:0 4px 16px rgba(0,0,0,.15)}' +
            '#assistantia-badge li a{display:block;padding:4px 12px}';
        document.head.appendChild(s);
    }

    function lire(params) {
        return fetch(url + '?' + params, { credentials: 'same-origin', headers: { Accept: 'application/json' } })
            .then(function (r) { return r.ok ? r.json() : null; })
            .catch(function () { return null; });
    }

    // ---------------- badge (toutes les pages) ----------------
    var badge = null;

    function majBadge() {
        lire('liste=1').then(function (d) {
            if (!d) { return; }
            if (!d.nombre) {
                if (badge) { badge.remove(); badge = null; }
                return;
            }
            if (!badge) {
                badge = el('div', { id: 'assistantia-badge' });
                document.body.appendChild(badge);
            }
            badge.textContent = '';
            var liste = el('ul', { hidden: '' });
            d.tickets.forEach(function (t) {
                var li = el('li');
                li.appendChild(el('a', { href: base + '/front/ticket.form.php?id=' + t.id },
                    '#' + t.id + ' – ' + (t.titre || 'sans titre')));
                liste.appendChild(li);
            });
            var bouton = el('button', { type: 'button', class: 'btn btn-warning',
                title: 'Réponses de l\'assistant à ajouter ou non à sa mémoire' },
                '🧠 ' + d.nombre + (d.nombre > 1 ? ' réponses' : ' réponse') + ' à valider');
            bouton.addEventListener('click', function () { liste.hidden = !liste.hidden; });
            badge.appendChild(liste);
            badge.appendChild(bouton);
        });
    }

    // ---------------- encadré (page d'un ticket) ----------------
    var boite = null, timer = null;

    function placer() {
        if (boite) { return boite; }
        boite = el('div', { id: 'assistantia-validation', role: 'region', 'aria-live': 'polite' });
        var fil = document.querySelector('.itil-timeline');
        if (fil) {
            fil.insertBefore(boite, fil.firstChild);
        } else {
            boite.className = 'flottant';
            document.body.appendChild(boite);
        }
        return boite;
    }

    function decider(decision, boutons) {
        boutons.forEach(function (b) { b.disabled = true; });
        fetch(url, {
            method: 'POST', credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
            body: JSON.stringify({ tickets_id: Number(ticketId), decision: decision })
        }).then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
            .then(function (res) {
                if (!res.ok) {
                    afficher(res.d && res.d.etat ? res.d : null, (res.d && res.d.erreur) || 'erreur');
                    return;
                }
                afficher(res.d);
                majBadge();
            })
            .catch(function () {
                boutons.forEach(function (b) { b.disabled = false; });
            });
    }

    function afficher(etat, erreur) {
        clearTimeout(timer);
        if (!etat || etat.etat === 'aucune') {
            if (boite) { boite.remove(); boite = null; }
            if (etat) { return; }
        }
        var b = placer();
        b.textContent = '';
        b.classList.remove('fait');
        if (erreur) {
            b.appendChild(el('div', {}, '⚠ Décision non enregistrée : ' + erreur));
        }
        if (!etat) { return; }
        if (etat.etat === 'a_valider') {
            b.appendChild(el('strong', {}, '🧠 Réponse de l\'assistant à valider'));
            b.appendChild(el('div', {}, 'L\'assistant a publié une réponse nouvelle dans ce ticket. ' +
                'Après l\'avoir relue dans le fil, faut-il l\'ajouter à sa mémoire ? ' +
                'Une demande équivalente recevra alors directement cette réponse.'));
            var actions = el('div', { class: 'actions' });
            var oui = el('button', { type: 'button', class: 'btn btn-success' }, 'Ajouter à la mémoire');
            var non = el('button', { type: 'button', class: 'btn btn-outline-secondary' }, 'Ne pas ajouter');
            oui.addEventListener('click', function () { decider('ajouter', [oui, non]); });
            non.addEventListener('click', function () { decider('refuser', [oui, non]); });
            actions.appendChild(oui);
            actions.appendChild(non);
            b.appendChild(actions);
            timer = setTimeout(majTicket, DELAI_TICKET);
        } else if (etat.etat === 'decidee') {
            b.appendChild(el('div', {}, '⏳ Décision enregistrée' + (etat.par ? ' par ' + etat.par : '') + ' : ' +
                (etat.decision === 'ajouter' ? 'ajouter à la mémoire' : 'ne pas ajouter') +
                '. L\'assistant l\'applique dans les prochaines secondes.'));
            timer = setTimeout(majTicket, DELAI_DECIDEE);
        } else if (etat.etat === 'appliquee') {
            b.classList.add('fait');
            b.appendChild(el('div', {}, etat.resultat === 'ajoutee'
                ? '✓ Réponse ajoutée à la mémoire de l\'assistant' + (etat.par ? ' (décision de ' + etat.par + ')' : '') + '.'
                : '✓ Réponse non ajoutée à la mémoire' + (etat.par ? ' (décision de ' + etat.par + ')' : '') + '.'));
        }
    }

    function majTicket() {
        lire('tickets_id=' + ticketId).then(function (d) { if (d) { afficher(d); } });
    }

    function demarrer() {
        style();
        majBadge();
        setInterval(majBadge, DELAI_BADGE);
        if (ticketId) { majTicket(); }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', demarrer);
    } else {
        demarrer();
    }
})();
