    function switchTab(name, btn) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('panel-' + name).classList.add('active');
    }

    function openWorkflowTab(name) {
      const button = Array.from(document.querySelectorAll('.tab-btn'))
        .find(item => (item.getAttribute('onclick') || '').includes(`'${name}'`));
      if (button) switchTab(name, button);
    }

    function escapeHtml(value) {
      const node = document.createElement('span');
      node.textContent = String(value ?? '');
      return node.innerHTML;
    }

    document.getElementById('logoutBtn').addEventListener('click', async () => {
      try {
        await fetch('/api/auth/logout', { method: 'POST' });
      } finally {
        window.location.reload();
      }
    });

    function openCatalogRecommendationForm() {
      const question = document.querySelector('#skinResult .product-question');
      if (!question) return;
      const affected = Number(currentSkinAnalysis?.affected_area_percent);
      const photoNote = Number.isFinite(affected)
        ? `Photo prise en compte : zone candidate d’acné estimée à ${affected.toFixed(2)} % de la surface. Ce masque indicatif n’est pas un diagnostic.`
        : 'Les suggestions utilisent le résultat indicatif du masque d’acné affiché ci-dessus.';
      question.innerHTML = `
        <strong>Aucun produit ? Voici les options du catalogue</strong>
        <p class="result-disclaimer">${escapeHtml(photoNote)} Les fiches fictives sont exclues.</p>
        <div class="catalog-profile">
          <label class="field">Type de peau
            <select id="catalogSkinType">
              <option value="Oily" selected>Grasse</option>
              <option value="Normal">Normale</option>
              <option value="Combination">Mixte</option>
              <option value="Dry">Sèche</option>
            </select>
          </label>
          <div class="catalog-checks">
            <label><input type="checkbox" id="catalogSensitive" /> Peau sensible</label>
            <label><input type="checkbox" id="catalogPregnant" /> Grossesse</label>
          </div>
          <label class="field">Allergies connues (optionnel, séparées par des virgules)
            <input type="text" id="catalogAllergies" placeholder="ex. parfum" />
          </label>
          <button type="button" class="btn" id="catalogRecommendBtn">Afficher les produits</button>
          <div class="catalog-products" id="catalogProductsResult" aria-live="polite"></div>
        </div>`;

      const button = document.getElementById('catalogRecommendBtn');
      const resultBox = document.getElementById('catalogProductsResult');
      button.addEventListener('click', async () => {
        button.disabled = true;
        button.textContent = 'Recherche dans le catalogue…';
        resultBox.innerHTML = '<div class="info-box">Recherche des produits correspondants…</div>';
        const allergies = document.getElementById('catalogAllergies').value
          .split(',').map(item => item.trim()).filter(Boolean);
        try {
          const response = await fetch('/api/catalog-recommendations', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              problem: currentSkinAnalysis?.problem || 'acné',
              skin_type: document.getElementById('catalogSkinType').value,
              sensitive_skin: document.getElementById('catalogSensitive').checked,
              pregnant: document.getElementById('catalogPregnant').checked,
              allergies,
              image_detected: Boolean(currentSkinAnalysis?.detected),
              affected_area_percent: Number(currentSkinAnalysis?.affected_area_percent) || 0,
            }),
          });
          const data = await response.json();
          if (!response.ok) throw new Error(data.detail || 'Impossible de lire le catalogue.');

          if (!data.recommendations.length) {
            const blocked = data.blocked_count
              ? `<br />${data.blocked_count} produit(s) écarté(s) par les filtres du profil.` : '';
            const message = escapeHtml(data.message || 'Aucun produit vérifié du catalogue ne correspond à ce profil.');
            const reasons = (data.blocked_reasons || []).map(escapeHtml);
            const reasonList = reasons.length
              ? `<ul class="blocked-reasons">${reasons.map(reason => `<li>${reason}</li>`).join('')}</ul>` : '';
            const disclaimer = data.disclaimer ? `<p class="result-disclaimer">${escapeHtml(data.disclaimer)}</p>` : '';
            resultBox.innerHTML = `<div class="warn-box">${message}${blocked}</div>${reasonList}${disclaimer}`;
          } else {
            let html = `<span class="badge badge-ok">${data.recommendations.length} produit(s) trouvé(s)</span>`;
            for (const warning of data.warnings) {
              html += `<div class="warn-box">${escapeHtml(warning)}</div>`;
            }
            html += data.recommendations.map(product => {
              const reasons = (product.raisons_recommandation || []).map(escapeHtml).join(' ');
              const productWarnings = (product.warnings || []).map(escapeHtml).join(' ');
              const source = String(product.source_url || '');
              const sourceLink = source.startsWith('https://')
                ? `<a href="${escapeHtml(source)}" target="_blank" rel="noopener noreferrer">Voir la fiche officielle ↗</a>` : '';
              return `<article class="catalog-product">
                <h4>${escapeHtml(product.nom)}</h4>
                <p><strong>${escapeHtml(product.marque)}</strong> · ${escapeHtml(product.categorie)}</p>
                <p><strong>Ingrédients indiqués :</strong> ${escapeHtml(product.actifs_cles)}</p>
                <p><strong>Explication :</strong> ${escapeHtml(product.utilisation_info)}</p>
                <p><strong>Précautions :</strong> ${escapeHtml(product.precautions)} ${productWarnings}</p>
                <p>${reasons}</p>${sourceLink}
              </article>`;
            }).join('');
            html += `<p class="result-disclaimer">${escapeHtml(data.disclaimer)}</p>`;
            resultBox.innerHTML = html;
          }
        } catch (error) {
          resultBox.innerHTML = `<div class="alert-box">Erreur : ${escapeHtml(error.message)}</div>`;
        } finally {
          button.disabled = false;
          button.textContent = 'Afficher les produits';
        }
      });
    }

    const skinInput = document.getElementById('skinInput');
    const skinPreview = document.getElementById('skinPreview');
    const skinImg = document.getElementById('skinImg');
    const skinBtn = document.getElementById('skinBtn');
    const skinResult = document.getElementById('skinResult');
    const skinSummary = document.getElementById('skinSummary');
    const skinEmpty = document.getElementById('skinEmpty');
    const skinText = document.getElementById('skinText');
    let skinFile = null;
    let currentSkinAnalysis = null;
    let skinUploadSaved = false;
    let skinPreviewUrl = null;
    const MAX_BROWSER_UPLOAD_BYTES = 9 * 1024 * 1024;
    const MAX_BROWSER_IMAGE_SIDE = 2600;

    async function prepareSkinPhoto(file) {
      if (file.size <= MAX_BROWSER_UPLOAD_BYTES) return file;

      let bitmap;
      try {
        bitmap = await createImageBitmap(file);
      } catch (error) {
        throw new Error('Le navigateur ne peut pas préparer cette image. Choisissez un fichier JPG, PNG ou WEBP.');
      }

      const scale = Math.min(1, MAX_BROWSER_IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d');
      if (!context) {
        bitmap.close();
        throw new Error('La préparation de la photo a échoué. Réessayez avec une autre image.');
      }
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      bitmap.close();

      for (const quality of [0.88, 0.80, 0.72, 0.64]) {
        const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', quality));
        if (blob && blob.size <= MAX_BROWSER_UPLOAD_BYTES) {
          const baseName = file.name.replace(/[.][^.]+$/, '') || 'photo-peau';
          return new File([blob], `${baseName}.jpg`, {
            type: 'image/jpeg',
            lastModified: Date.now(),
          });
        }
      }
      throw new Error('La photo reste trop lourde après réduction. Choisissez une image plus petite.');
    }

    skinInput.addEventListener('change', async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      skinFile = null;
      skinUploadSaved = false;
      currentSkinAnalysis = null;
      skinSummary.hidden = true;
      skinBtn.disabled = true;
      skinText.textContent = 'Préparation de la photo…';
      skinResult.style.display = 'none';
      try {
        skinFile = await prepareSkinPhoto(f);
        if (skinPreviewUrl) URL.revokeObjectURL(skinPreviewUrl);
        skinPreviewUrl = URL.createObjectURL(skinFile);
        skinImg.src = skinPreviewUrl;
        skinText.textContent = skinFile.size < f.size
          ? `Photo préparée : ${f.name} (${(f.size / 1024 / 1024).toFixed(1)} Mo → ${(skinFile.size / 1024 / 1024).toFixed(1)} Mo)`
          : `Photo sélectionnée : ${f.name}`;
        skinPreview.style.display = 'block';
        skinBtn.disabled = false;
        skinEmpty.innerHTML = '<span class="skin-empty-icon">01</span><strong>Photo prête à analyser</strong><p>Le modèle va proposer un masque des zones candidates.</p>';
        skinEmpty.style.display = 'grid';
      } catch (error) {
        skinText.textContent = `Photo sélectionnée : ${f.name}`;
        skinEmpty.innerHTML = '<div class="alert-box">' + escapeHtml(error.message) + '</div>';
        skinEmpty.style.display = 'grid';
      }
    });

    skinBtn.addEventListener('click', async () => {
      if (!skinFile) return;
      skinBtn.disabled = true;
      skinBtn.textContent = 'Analyse en cours…';
      skinResult.style.display = 'none';
      skinEmpty.innerHTML = '<span class="skin-empty-icon">01</span><strong>Analyse en cours</strong><p>Le modèle prépare le masque des zones candidates.</p>';
      skinEmpty.style.display = 'grid';

      const formData = new FormData();
      formData.append('file', skinFile);
      try {
        const response = await fetch('/api/analyze-acne', { method: 'POST', body: formData });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Analyse de la photo impossible.');
        currentSkinAnalysis = { ...data, problem: 'acné' };
        const statusText = data.detected ? 'Zone candidate repérée' : 'Aucune zone au-dessus du seuil';
        skinSummary.innerHTML = data.detected
          ? `<strong>Problème estimé : ${escapeHtml(data.estimated_problem || 'imperfections possibles')}</strong><p>${escapeHtml(data.acne_guess || 'Des zones candidates d’imperfections ont été repérées.')}</p><p>Surface masquée estimée : ${Number(data.affected_area_percent).toFixed(2)} % de la photo. Ce n’est pas un diagnostic.</p>`
          : '<strong>Résultat indicatif</strong><p>Le modèle n’a pas repéré de zone candidate d’acné au-dessus du seuil sur cette photo. Cela ne permet pas d’exclure un problème de peau.</p><p>Le modèle ne distingue pas les types d’acné et ne pose pas de diagnostic.</p>';
        skinSummary.hidden = false;
        skinResult.innerHTML = `<div class="info-box"><strong>${statusText}</strong><br />Surface masquée estimée : ${data.affected_area_percent.toFixed(2)} % · ${data.width} × ${data.height} px<br />Photo conservée dans <code>data/uploads</code>.</div>
          <div class="segmentation-results">
            <figure><figcaption>Masque prédit</figcaption><img src="${data.mask_data_url}" alt="Masque estimé, blanc = zone candidate" /></figure>
            <figure><figcaption>Superposition rouge</figcaption><img src="${data.overlay_data_url}" alt="Zones candidates superposées à la photo" /></figure>
          </div>
          ${data.detected ? `<section class="product-question"><strong>Avez-vous déjà un produit pour l’acné ?</strong><div class="product-choice-row"><button type="button" class="secondary-btn" id="productChoiceYes">Oui, j’ai un produit</button><button type="button" class="secondary-btn" id="productChoiceNo">Non, pas encore</button></div></section>` : ''}
          <p class="result-disclaimer">Le modèle peut manquer des boutons ou signaler d’autres zones. Vérifiez visuellement ce résultat : ce n’est pas un diagnostic.</p>`;
        const triageForm = new FormData();
        triageForm.append('file', skinFile);
        try {
          const triageResponse = await fetch('/api/triage-lesion', { method: 'POST', body: triageForm });
          const triage = await triageResponse.json();
          if (triageResponse.ok) {
            skinResult.insertAdjacentHTML('beforeend', `<section class="info-box"><strong>Orientation prudente de la lésion</strong><p>${escapeHtml(triage.message)}</p><small>${escapeHtml(triage.disclaimer)}</small></section>`);
          }
        } catch (_) { /* Le résultat acne reste visible si le triage échoue. */ }
        skinResult.style.display = 'block';
        skinEmpty.style.display = 'none';
        skinUploadSaved = true;
        const yesChoice = document.getElementById('productChoiceYes');
        const noChoice = document.getElementById('productChoiceNo');
        if (yesChoice) yesChoice.addEventListener('click', () => openWorkflowTab('ocr'));
        if (noChoice) noChoice.addEventListener('click', openCatalogRecommendationForm);
      } catch (error) {
        skinResult.innerHTML = '<div class="alert-box">Import impossible : ' + error.message + '</div>';
        skinResult.style.display = 'block';
        skinEmpty.style.display = 'none';
      } finally {
        skinBtn.disabled = skinUploadSaved;
        skinBtn.textContent = 'Analyser la photo';
      }
    });

    //
    const ocrInput = document.getElementById('ocrInput');
    const ocrPreview = document.getElementById('ocrPreview');
    const ocrImg = document.getElementById('ocrImg');
    document.querySelectorAll('.ocr-sample').forEach(sampleButton => sampleButton.addEventListener('click', async () => {
      const name = sampleButton.dataset.sample;
      const response = await fetch('/assets/ocr-example?name=' + encodeURIComponent(name));
      const blob = await response.blob();
      const file = new File([blob], name, { type: 'image/png' });
      const transfer = new DataTransfer();
      transfer.items.add(file);
      ocrInput.files = transfer.files;
      ocrInput.dispatchEvent(new Event('change', { bubbles: true }));
    }));
    const ocrBtn = document.getElementById('ocrBtn');
    const ocrResult = document.getElementById('ocrResult');
    const ocrText = document.getElementById('ocrText');
    let ocrFile = null;

    ocrInput.addEventListener('change', (e) => {
      const f = e.target.files[0];
      if (!f) return;
      ocrFile = f;
      ocrText.innerHTML = 'Étiquette sélectionnée : <strong>' + f.name + '</strong>';
      ocrImg.src = URL.createObjectURL(f);
      ocrPreview.style.display = 'block';
      ocrBtn.disabled = false;
      ocrResult.style.display = 'none';
    });

    ocrBtn.addEventListener('click', async () => {
      if (!ocrFile) return;
      ocrBtn.disabled = true;
      ocrBtn.textContent = 'Lecture OCR en cours...';
      ocrResult.style.display = 'none';

      const formData = new FormData();
      formData.append('file', ocrFile);
      formData.append('pregnant', document.getElementById('ocrPregnant').checked);
      formData.append('sensitive_skin', document.getElementById('ocrSensitive').checked);
      formData.append('allergies', document.getElementById('ocrAllergies').value);

      try {
        const res = await fetch('/api/ocr', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Erreur serveur');

        let compatHtml = data.ingredients_count === 0
          ? `<div class="warn-box">${data.message || 'Aucune liste INCI fiable reconnue. Choisissez une vraie photo nette de la liste au dos de l’emballage.'}</div>`
          : (data.safety.is_compatible
            ? '<span class="badge badge-ok">Compatible avec votre profil</span>'
            : '<span class="badge badge-alert">Ingrédient(s) bloqué(s) pour votre profil</span>');

        for (const b of data.safety.blocked) {
          compatHtml += `<div class="alert-box"><strong>${escapeHtml(b.ingredient)}</strong> : ${escapeHtml(b.reason)}</div>`;
        }
        for (const w of data.safety.warnings) {
          compatHtml += `<div class="warn-box">${escapeHtml(w)}</div>`;
        }

        let highlightsHtml = '';
        if (data.highlights.length > 0) {
          highlightsHtml = '<h3 style="margin:14px 0 6px;font-size:15px"> Actifs repérés :</h3>';
          for (const h of data.highlights) {
            highlightsHtml += `<div class="info-box"><strong>${escapeHtml(h.ingredient)}</strong> : ${escapeHtml(h.note)}</div>`;
          }
        }

        const chips = data.ingredients.map(i => `<span class="chip">${escapeHtml(i)}</span>`).join('');
        document.getElementById('llmIngredients').value = data.ingredients.join(', ');
        ocrResult.innerHTML = `
          ${compatHtml}
          ${data.ingredients_count > 0 ? `<p style="margin:6px 0;font-size:14px"><strong>${data.ingredients_count}</strong> ingrédient(s) détecté(s)</p>` : '<p style="margin:6px 0;font-size:14px"><strong>Aucun ingrédient reconnu.</strong></p>'}
          ${highlightsHtml}
          <h3 style="margin:14px 0 6px;font-size:15px"> Liste INCI extraite :</h3>
          <div class="chips">${chips || '<em>Aucun ingrédient lisible détecté.</em>'}</div>
        `;
        ocrResult.style.display = 'block';
        if (data.ingredients.length > 0) {
          await evaluateScannedProduct(data.ingredients);
        }
      } catch (err) {
        ocrResult.innerHTML = '<div class="alert-box">Erreur : ' + escapeHtml(err.message) + '</div>';
        ocrResult.style.display = 'block';
      } finally {
        ocrBtn.disabled = false;
        ocrBtn.textContent = 'Lire & vérifier compatibilité';
      }
    });

    async function evaluateScannedProduct(ingredients) {
      const button = document.getElementById('llmEvaluateBtn');
      const resultBox = document.getElementById('llmEvaluateResult');
      if (!ingredients.length) {
        resultBox.innerHTML = '<div class="warn-box">Scannez une étiquette ou saisissez les ingrédients avant l’évaluation.</div>';
        resultBox.style.display = 'block';
        return;
      }
      button.disabled = true;
      button.textContent = 'Évaluation Groq en cours…';
      resultBox.innerHTML = '<div class="info-box">Analyse des ingrédients avec Qwen…</div>';
      resultBox.style.display = 'block';
      try {
        const response = await fetch('/api/evaluate-product', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ingredients,
            problem: document.getElementById('llmProblem').value,
            pregnant: document.getElementById('ocrPregnant').checked,
            sensitive_skin: document.getElementById('ocrSensitive').checked,
            allergies: document.getElementById('ocrAllergies').value
              .split(',').map(item => item.trim()).filter(Boolean),
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Évaluation Groq impossible.');
        const avoided = (data.ingredients_a_eviter || []).map(escapeHtml).join(', ');
        let alternativesHtml = '';
        if (data.alternatives_required) {
          const products = data.alternatives || [];
          alternativesHtml = '<h3 style="margin:16px 0 8px;font-size:15px">Suggestions générées par Groq (LLM)</h3>';
          if (products.length) {
            alternativesHtml += products.map(product => `
              <div class="info-box">
                <strong>${escapeHtml(product.nom)}</strong> — ${escapeHtml(product.marque)}
                <p><strong>Type :</strong> ${escapeHtml(product.categorie || 'Soin visage')}</p>
                <p>${escapeHtml(product.utilisation_info || '')}</p>
                ${product.actif ? `<p><strong>Actif mentionné :</strong> ${escapeHtml(product.actif)}</p>` : ''}
                <p><strong>Précautions :</strong> ${escapeHtml(product.precautions || 'Vérifiez la composition exacte sur le produit.')}</p>
              </div>`).join('');
          } else {
            alternativesHtml += `<div class="warn-box">${escapeHtml(data.alternatives_message || 'Groq n’a pas renvoyé de suggestion. Réessayez.')}</div>`;
          }
        }
        resultBox.innerHTML = `
          <span class="badge ${data.verdict === 'adapté' ? 'badge-ok' : 'badge-alert'}">${escapeHtml(data.verdict)}</span>
          <p>${escapeHtml(data.justification)}</p>
          ${avoided ? `<p><strong>Ingrédients à éviter :</strong> ${avoided}</p>` : ''}
          ${alternativesHtml}
          <p class="result-disclaimer">${escapeHtml(data.avertissement)}</p>`;
      } catch (error) {
        resultBox.innerHTML = `<div class="alert-box">Erreur : ${escapeHtml(error.message)}</div>`;
      } finally {
        button.disabled = false;
        button.textContent = 'Réévaluer le produit';
      }
    }

    document.getElementById('llmEvaluateBtn').addEventListener('click', async () => {
      const ingredients = document.getElementById('llmIngredients').value
        .split(',').map(item => item.trim()).filter(Boolean);
      await evaluateScannedProduct(ingredients);
    });

    //
    document.getElementById('actifsBtn').addEventListener('click', async () => {
      const box = document.getElementById('actifsResult');
      const allergiesRaw = document.getElementById('actifsAllergies').value;
      const payload = {
        age_group: document.getElementById('ageGroup').value,
        skin_type: document.getElementById('skinType').value,
        concern: document.getElementById('concern').value,
        sensitive_skin: document.getElementById('actifsSensitive').checked,
        pregnant: document.getElementById('actifsPregnant').checked,
        vision_alert: document.getElementById('actifsAlert').checked,
        allergies: allergiesRaw ? allergiesRaw.split(',').map(s => s.trim()).filter(Boolean) : [],
      };

      const res = await fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!data.allowed) {
        box.innerHTML = `<span class="badge badge-alert">Bloqué par les garde-fous</span><div class="alert-box">${data.reason}</div>`;
        box.style.display = 'block';
        return;
      }

      if (data.recommendations.length === 0) {
        box.innerHTML = `<div class="warn-box">Aucune combinaison compatible trouvée pour ce profil strict (vérifiez vos filtres ou allergies).</div>`;
        box.style.display = 'block';
        return;
      }

      let html = `<span class="badge badge-ok">${data.count} combinaison(s) recommandée(s)</span>`;
      for (const rec of data.recommendations) {
        const pairs = rec.ingredients.map((ing, i) => `<strong>${ing}</strong> (${rec.concentrations[i] || ''})`).join(' + ');
        html += `<div class="rec-card">
          <div style="font-size:12px;color:#64748b;margin-bottom:4px">${rec.skin_subtype} Â· Type : ${rec.internal_type}</div>
          <div style="font-size:15px;margin-bottom:6px">${pairs}</div>
          <div style="font-size:13px;color:#334155">${rec.effects}</div>
        </div>`;
      }
      box.innerHTML = html;
      box.style.display = 'block';
    });

    const chatHistory = [];
    const chatForm = document.getElementById('chatForm');
    const chatInput = document.getElementById('chatInput');
    const chatMessages = document.getElementById('chatMessages');
    const chatNotice = document.getElementById('chatNotice');
    const chatSend = document.getElementById('chatSend');

    function addChatMessage(role, content) {
      const message = document.createElement('div');
      message.className = `chat-message ${role}`;
      message.textContent = content;
      chatMessages.appendChild(message);
      chatMessages.scrollTop = chatMessages.scrollHeight;
      return message;
    }

    chatForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      const question = chatInput.value.trim();
      if (!question || chatSend.disabled) return;

      chatHistory.push({ role: 'user', content: question });
      addChatMessage('user', question);
      chatInput.value = '';
      chatSend.disabled = true;
      chatSend.textContent = 'Réponse en cours…';
      chatNotice.textContent = 'Connexion au chatbot…';
      const pending = addChatMessage('assistant', 'Je prépare une réponse…');

      try {
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ messages: chatHistory.slice(-12) }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Le chatbot ne peut pas répondre pour le moment.');
        pending.textContent = data.answer;
        chatHistory.push({ role: 'assistant', content: data.answer });
        chatNotice.textContent = data.avertissement || '';
      } catch (error) {
        pending.textContent = `Erreur : ${error.message}`;
        pending.classList.add('error');
        chatNotice.textContent = 'Vérifiez la connexion et la configuration Groq, puis réessayez.';
      } finally {
        chatSend.disabled = false;
        chatSend.textContent = 'Envoyer';
        chatInput.focus();
        chatMessages.scrollTop = chatMessages.scrollHeight;
      }
    });

    chatInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        chatForm.requestSubmit();
      }
    });
