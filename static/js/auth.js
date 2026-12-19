    const tabs = document.querySelectorAll('.auth-tab');
    const loginForm = document.getElementById('loginForm');
    const registerForm = document.getElementById('registerForm');
    const authMessage = document.getElementById('authMessage');
    const authTitle = document.getElementById('authTitle');
    const authSubtitle = document.getElementById('authSubtitle');
    const authPanel = document.getElementById('authPanel');
    function setMode(mode) {
      const registering = mode === 'register';
      tabs.forEach(tab => tab.classList.toggle('active', tab.dataset.mode === mode));
      loginForm.classList.toggle('active', !registering);
      registerForm.classList.toggle('active', registering);
      authTitle.textContent = registering ? 'Créer votre espace' : 'Bienvenue';
      authSubtitle.textContent = registering ? 'Quelques informations pour commencer.' : 'Connectez-vous pour accéder à votre espace.';
      authMessage.textContent = '';
    }
    tabs.forEach(tab => tab.addEventListener('click', () => setMode(tab.dataset.mode)));
    document.querySelectorAll('.js-open-auth').forEach(button => button.addEventListener('click', () => {
      authPanel.classList.add('open');
      setMode(button.dataset.mode || 'login');
      (button.dataset.mode === 'register' ? document.getElementById('registerEmail') : document.getElementById('loginEmail')).focus();
    }));
    document.getElementById('closeAuth').addEventListener('click', () => authPanel.classList.remove('open'));
    authPanel.addEventListener('click', event => { if (event.target === authPanel) authPanel.classList.remove('open'); });
    document.addEventListener('keydown', event => { if (event.key === 'Escape') authPanel.classList.remove('open'); });
    async function submitAuth(form, endpoint, payload) {
      const button = form.querySelector('button[type="submit"]');
      button.disabled = true;
      authMessage.style.color = '#617580';
      authMessage.textContent = 'Connexion en cours…';
      try {
        const response = await fetch(endpoint, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Impossible de continuer.');
        window.location.reload();
      } catch (error) {
        authMessage.style.color = '#9b3f36';
        authMessage.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    }
    loginForm.addEventListener('submit', event => {
      event.preventDefault();
      submitAuth(loginForm, '/api/auth/login', {
        email: document.getElementById('loginEmail').value,
        password: document.getElementById('loginPassword').value,
      });
    });
    registerForm.addEventListener('submit', event => {
      event.preventDefault();
      const password = document.getElementById('registerPassword').value;
      if (password !== document.getElementById('confirmPassword').value) {
        authMessage.textContent = 'Les deux mots de passe ne correspondent pas.';
        return;
      }
      submitAuth(registerForm, '/api/auth/register', {
        email: document.getElementById('registerEmail').value,
        password,
      });
    });
